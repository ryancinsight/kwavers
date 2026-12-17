//! Stolt f-k (frequency–wavenumber) migration for zero-angle plane-wave RF data.
//!
//! Migration focuses the hyperbolic diffraction moveout of each scatterer back to
//! its true position. The Stolt method does this in the 2-D Fourier domain in
//! `O(N log N)`: it remaps the data spectrum `S(k_x, ω)` onto the image spectrum
//! `R(k_x, k_ẑ)` through the exploding-reflector dispersion relation
//!
//! ```text
//! ω = v̂ · sign(k_ẑ) · √(k_x² + k_ẑ²),   v̂ = c/√(1 + cos θ + sin² θ) = c/√2  (θ = 0),
//! ```
//!
//! with the obliquity Jacobian `∂ω/∂k_ẑ = v̂ k_ẑ / √(k_x²+k_ẑ²)`, then inverse-FFTs
//! to the image on the ERM depth grid `ẑ = v̂·t`. This is the
//! production-quality alternative to delay-and-sum for plane-wave imaging.
//!
//! # Plane-wave exploding-reflector model
//!
//! A zero-angle plane-wave echo from a scatterer at `(x₀, z₀)` reaches element
//! `x` at `t = (z₀ + √((x − x₀)² + z₀²))/c` (transmit leg plus receive leg), not
//! the monostatic `2√((x − x₀)² + z₀²)/c` of synthetic-aperture data. Garcia et
//! al. (2013, eqs. 9–12) fit it with an exploding-reflector hyperbola of
//! velocity `v̂ = c/√(1 + cos θ + sin² θ)`; at θ = 0 matching the apex time
//! `2z₀/c` and curvature `1/(c z₀)` gives `v̂ = c/√2` and an ERM depth
//! `ẑ₀ = √2·z₀`. The axial rescale `z = ẑ/√2 = (c/2)·t` maps ERM depth back to
//! true depth, so output bin `j` lies at `z = j·(c/2)·dt`. The monostatic
//! velocity `c/2` leaves plane-wave hyperbolae under-migrated (issue #1297).
//!
//! # References
//! - Stolt, R. H. (1978). "Migration by Fourier transform." *Geophysics*, 43(1), 23–48.
//! - Garcia, D., et al. (2013). "Stolt's f-k migration for plane wave ultrasound
//!   imaging." *IEEE TUFFC*, 60(9), 1853–1867.

use kwavers_math::fft::Complex64;
use kwavers_math::fft::{fft_2d_complex, ifft_2d_complex};
use leto::Array2 as LetoArray2;
use leto::Array2;

const TAU: f64 = std::f64::consts::TAU;

/// Angular frequency / wavenumber at FFT bin `bin` for an axis of length `n`
/// sampled at spacing `d` (handles the negative-frequency wrap-around).
#[inline]
fn ang_bin(bin: usize, n: usize, d: f64) -> f64 {
    let m = if bin <= n / 2 {
        bin as f64
    } else {
        bin as f64 - n as f64
    };
    TAU * m / (n as f64 * d)
}

/// Stolt f-k migration of zero-angle (unsteered) plane-wave RF data.
///
/// - `data[ix, it]` = `s(x, t)` — receive RF after plane-wave transmit.
/// - `dx` lateral element pitch \`m`; `dt` time sampling \`s`; `sound_speed` `c` \[m/s].
///
/// Returns the migrated image `image[ix, iz]` = `r(x, z)` on the depth grid
/// `z = (c/2)·t` (same shape as the input). The data are migrated with the
/// plane-wave ERM velocity `v̂ = c/√2` (Garcia et al. 2013, eqs. 9–12, at θ = 0) on
/// the ERM depth grid `ẑ = v̂·t`, which the axial rescale `z = ẑ/√2` maps onto
/// `z = (c/2)·t`. Monostatic synthetic-aperture data (`t = 2r/c`) need
/// `v = c/2` instead and are not this function's input.
///
#[must_use]
pub fn fk_stolt_migration(data: &Array2<f64>, dx: f64, dt: f64, sound_speed: f64) -> Array2<f64> {
    let [nx, nt] = data.shape();
    if nx == 0 || nt == 0 {
        return Array2::zeros((nx, nt));
    }
    // Garcia et al. (2013) ERM velocity at θ = 0: c/√(1 + cos 0 + sin² 0).
    let v = sound_speed * std::f64::consts::FRAC_1_SQRT_2;
    // ERM depth step dẑ = v̂·dt; bin j is at true depth z = ẑ/√2 = (c/2)·j·dt.
    let dz = v * dt;

    // Zero-pad the time axis to 2·nt: the Stolt remap draws image bins from
    // higher data frequencies (|ω| = v̂|k| ≥ v̂|k_ẑ|), so on an unpadded record
    // the circular FFT wraps late diffraction tails onto the focus.
    let ntp = 2 * nt;

    // real RF → complex, then 2-D FFT over (x, t) → S(k_x, ω)
    let mut s0 = Array2::<Complex64>::zeros((nx, ntp));
    for ([i, j], &val) in data.indexed_iter() {
        s0[[i, j]] = Complex64::new(val, 0.0);
    }
    let s = fft_2d_complex(&s0);

    let kx: Vec<f64> = (0..nx).map(|i| ang_bin(i, nx, dx)).collect();
    let omega_bin_scale = (ntp as f64) * dt / TAU; // ω → continuous bin index

    // remap onto the image spectrum R(k_x, k_ẑ)
    let mut r: LetoArray2<Complex64> = Array2::<Complex64>::zeros((nx, ntp));
    for i in 0..nx {
        let kx2 = kx[i] * kx[i];
        for l in 0..ntp {
            let kz = ang_bin(l, ntp, dz);
            let kmag = (kx2 + kz * kz).sqrt();
            if kmag == 0.0 {
                r[[i, l]] = s[[i, 0]]; // DC passes through
                continue;
            }
            // target ω on the data axis (same sign as k_ẑ), then its fractional bin
            let omega = v * kmag * kz.signum();
            let m = (omega * omega_bin_scale).rem_euclid(ntp as f64);
            if !m.is_finite() {
                continue;
            }
            let m0 = (m.floor() as usize) % ntp;
            let m1 = (m0 + 1) % ntp;
            let frac = m - m.floor();
            let sval = s[[i, m0]] * (1.0 - frac) + s[[i, m1]] * frac;
            let jacobian = v * kz.abs() / kmag; // obliquity factor
            r[[i, l]] = sval * jacobian;
        }
    }

    // inverse FFT, keep the real part on the first nt depth bins
    let img = ifft_2d_complex(&r);
    Array2::from_shape_fn((nx, nt), |[i, j]| img[[i, j]].re)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argmax2(a: &Array2<f64>) -> (usize, usize) {
        let mut best = (0usize, 0usize);
        let mut bv = f64::NEG_INFINITY;
        for ([i, j], &v) in a.indexed_iter() {
            if v.abs() > bv {
                bv = v.abs();
                best = (i, j);
            }
        }
        best
    }

    /// A flat (horizontal) reflector at depth z0 produces a flat event at
    /// t0 = 2 z0 / c. Migration must place its energy back at depth z0 = v·t0.
    #[test]
    fn flat_reflector_maps_to_correct_depth() {
        let (nx, nt) = (32, 256);
        let c = 1540.0;
        let dx = 3.0e-4;
        let dt = 1.0 / 20.0e6; // 20 MHz sampling
        let v = 0.5 * c;
        let dz = v * dt;

        // reflector depth and the flat arrival time
        let z0: f64 = 60.0 * dz; // 60 samples deep
        let t0: f64 = z0 / v; // = 2 z0 / c
        let j0 = (t0 / dt).round() as usize;

        // flat event: a short Gaussian pulse at t0, identical for every x
        let mut data = Array2::<f64>::zeros((nx, nt));
        let sigma = 2.0;
        for i in 0..nx {
            for j in 0..nt {
                let dj = j as f64 - j0 as f64;
                data[[i, j]] = (-(dj * dj) / (2.0 * sigma * sigma)).exp();
            }
        }

        let img = fk_stolt_migration(&data, dx, dt, c);
        // energy per depth row (kx=0 dominated); find the peak depth
        let mut depth_energy = vec![0.0; nt];
        for j in 0..nt {
            for i in 0..nx {
                depth_energy[j] += img[[i, j]] * img[[i, j]];
            }
        }
        let peak_depth = depth_energy
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        // expected migrated depth index ≈ z0/dz = 60
        let expected = (z0 / dz).round() as usize;
        assert!(
            (peak_depth as i64 - expected as i64).abs() <= 3,
            "flat reflector migrated to depth bin {peak_depth}, expected ≈ {expected}"
        );
    }

    /// Lateral −6 dB width (in bins) of `|img|` along x at depth bin `j`.
    fn lateral_width_6db(img: &Array2<f64>, j: usize) -> usize {
        let [nx, _] = img.shape();
        let row: Vec<f64> = (0..nx).map(|i| img[[i, j]].abs()).collect();
        let peak = row.iter().copied().fold(0.0_f64, f64::max);
        row.iter().filter(|&&v| v >= 0.5 * peak).count()
    }

    /// Zero-angle plane-wave echo of a point scatterer at `(x0, z0)` arrives at
    /// receive element `x` at `t(x) = (z0 + √((x − x0)² + z0²))/c` (transmit leg
    /// `z0/c`, receive leg `r/c`). Migration
    /// with the ERM velocity `v̂ = c/√2` (Garcia et al. 2013, eqs. 9–12, at θ = 0) and
    /// the axial map `z = c·t/2` must collapse it to a spot at `(x0, z0)`.
    /// The monostatic velocity `c/2` leaves the hyperbola under-migrated, with
    /// a lateral −6 dB width several pitches wide (issue #1297).
    #[test]
    fn plane_wave_point_scatterer_focuses_at_true_position() {
        let (nx, nt) = (96, 1024);
        let c = 1540.0;
        let dx = 3.0e-4;
        let dt = 1.0 / 40.0e6;
        let dz = 0.5 * c * dt; // output depth grid z = (c/2)·t

        let ix0 = nx / 2;
        let x0 = ix0 as f64 * dx;
        let z0 = 15.0e-3;

        // 5 MHz Gaussian-modulated pulse on the plane-wave moveout
        let f0 = 5.0e6;
        let sigma_t = 0.6 / f0;
        let mut data = Array2::<f64>::zeros((nx, nt));
        for i in 0..nx {
            let x = i as f64 * dx;
            let t0 = (z0 + (x - x0).hypot(z0)) / c;
            for j in 0..nt {
                let tau = j as f64 * dt - t0;
                data[[i, j]] =
                    (-(tau * tau) / (2.0 * sigma_t * sigma_t)).exp() * (TAU * f0 * tau).cos();
            }
        }

        let img = fk_stolt_migration(&data, dx, dt, c);
        let (pi, pj) = argmax2(&img);
        let expected_z = (z0 / dz).round() as i64;
        assert!(
            (pi as i64 - ix0 as i64).abs() <= 1,
            "lateral focus at x-bin {pi}, expected {ix0}"
        );
        assert!(
            (pj as i64 - expected_z).abs() <= 4,
            "axial focus at z-bin {pj}, expected {expected_z}"
        );
        // diffraction-limited spot: λ·z/D ≈ 0.3 mm·15/28.8 ≈ 0.5 pitch; allow 3
        let width = lateral_width_6db(&img, pj);
        assert!(width <= 3, "lateral −6 dB width {width} bins, expected ≤ 3");
    }
}
