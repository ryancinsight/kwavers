//! Wavenumber helpers and the k-space leapfrog step bound.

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

/// Tissue-like power law, α = 0.75 dB/(MHz^1.5·cm), y = 1.5, in Np/((rad/s)^y·m)
/// (k-Wave `db2neper`), with c = 1500 m/s on a 0.1 mm grid.
mod absorbing {
    use super::super::{
        kspace_max_wavenumber, kspace_time_step_limit, kspace_time_step_limit_with, KSpaceLoss,
        PowerLawLoss,
    };
    use std::f64::consts::{LN_10, PI, TAU};

    const C: f64 = 1500.0;
    const Y: f64 = 1.5;

    fn alpha_si(db: f64) -> f64 {
        // 20·log10(e) dB per neper, 100 cm per m, MHz → rad/s.
        db / (20.0 / LN_10) * 100.0 * (1.0e-6 / TAU).powf(Y)
    }

    fn tau_eta(db: f64) -> (f64, f64) {
        let a = alpha_si(db);
        (
            -2.0 * a * C.powf(Y - 1.0),
            2.0 * a * C.powf(Y) * (PI * Y / 2.0).tan(),
        )
    }

    fn k_max() -> f64 {
        kspace_max_wavenumber([64, 64, 64], [1.0e-4; 3])
    }

    fn loss(db: f64) -> PowerLawLoss {
        let (tau, eta) = tau_eta(db);
        PowerLawLoss::fold([(tau, eta, Y)], k_max()).unwrap()
    }

    /// k-Wave `checkStability.m`, absorbing branch, as written there: the
    /// κ = 1 estimate, then fixed-point iteration (here to f64 precision).
    fn k_wave_fixed_point(db: f64, c_ref: f64) -> f64 {
        let (tau, eta) = tau_eta(db);
        let k = k_max();
        let temp1 = C * tau * k.powf(Y - 1.0);
        let temp2 = 1.0 - eta * k.powf(Y - 1.0);
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
        let kappa = |dt: f64| sinc(c_ref * k * dt / 2.0);
        let solve = |dt: f64| {
            let temp3 = temp1 * kappa(dt);
            (temp3 + temp3.mul_add(temp3, 4.0 * temp2).sqrt()) / (temp2 * k * kappa(dt) * C)
        };
        let mut dt = (temp1 + temp1.mul_add(temp1, 4.0 * temp2).sqrt()) / (temp2 * k * C);
        for _ in 0..1_000_000 {
            let next = solve(dt);
            if (next - dt).abs() <= 1e-15 * dt {
                return next;
            }
            dt = next;
        }
        panic!("k-Wave fixed point did not converge");
    }

    /// Spectral radius of the top mode's step `(w, r) → (w', r')` with
    /// `w = iρ₀c·û`, `r = c²ρ̂`, `a = κ·c·k·Δt`:
    /// `p = B·r + A·κ·w`, `w' = w + a·p`, `r' = r − a·w'`, the kwavers/k-Wave
    /// first-order update with the absorbing equation of state.
    fn spectral_radius(db: f64, c_ref: f64, dt: f64) -> f64 {
        let (tau, eta) = tau_eta(db);
        let k = k_max();
        let x = 0.5 * c_ref * k * dt;
        let kappa = if x == 0.0 { 1.0 } else { x.sin() / x };
        let a = kappa * C * k * dt;
        let big_a = C * tau * k.powf(Y - 1.0);
        let big_b = 1.0 - eta * k.powf(Y - 1.0);
        let m = [
            [1.0 + a * big_a * kappa, a * big_b],
            [-a * (1.0 + a * big_a * kappa), 1.0 - a * a * big_b],
        ];
        let trace = m[0][0] + m[1][1];
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let disc = trace * trace / 4.0 - det;
        if disc >= 0.0 {
            let root = disc.sqrt();
            (trace / 2.0 + root).abs().max((trace / 2.0 - root).abs())
        } else {
            det.sqrt()
        }
    }

    #[test]
    fn bound_is_k_waves_absorbing_check_stability() {
        for db in [0.75, 20.0] {
            for c_ref in [C, 0.8 * C] {
                let bound = kspace_time_step_limit_with(&loss(db), c_ref, C, k_max());
                let k_wave = k_wave_fixed_point(db, c_ref);
                assert!(
                    (bound - k_wave).abs() <= 1e-12 * k_wave,
                    "α = {db}, c_ref = {c_ref}: {bound} vs k-Wave {k_wave}"
                );
            }
        }
    }

    #[test]
    fn bound_is_the_top_mode_stability_edge() {
        for db in [0.75, 20.0] {
            for c_ref in [C, 0.8 * C, 0.0] {
                let bound = kspace_time_step_limit_with(&loss(db), c_ref, C, k_max());
                assert!(bound.is_finite() && bound > 0.0, "{bound}");
                let inside = spectral_radius(db, c_ref, 0.999 * bound);
                let outside = spectral_radius(db, c_ref, 1.001 * bound);
                assert!(inside <= 1.0 + 1e-12, "α {db} c_ref {c_ref}: {inside}");
                assert!(outside > 1.0, "α {db} c_ref {c_ref}: {outside}");
            }
        }
    }

    #[test]
    fn absorption_makes_the_corrected_operator_conditionally_stable() {
        // Lossless with c_ref = c_max: no bound. A tissue power law: finite,
        // and below the κ = 1 Fourier limit 2/(c·k_max) for strong loss.
        assert_eq!(kspace_time_step_limit(C, C, k_max()), f64::INFINITY);
        let fourier = 2.0 / (C * k_max());
        let tissue = kspace_time_step_limit_with(&loss(0.75), C, C, k_max());
        assert!(tissue.is_finite() && tissue < 2.0 * fourier, "{tissue}");
        let strong = kspace_time_step_limit_with(&loss(20.0), C, C, k_max());
        assert!(strong < tissue && strong < fourier, "{strong}");
    }

    #[test]
    fn lossless_cells_fold_to_no_power_law() {
        assert!(PowerLawLoss::fold([(0.0, 0.0, Y); 4], k_max()).is_none());
        let (tau, eta) = tau_eta(0.75);
        let strong = tau_eta(20.0);
        // The strongest cell sets both folds; a lossless cell is skipped.
        let mixed = PowerLawLoss::fold(
            [(tau, eta, Y), (0.0, 0.0, 1.1), (strong.0, strong.1, Y)],
            k_max(),
        );
        assert_eq!(mixed, Some(loss(20.0)));
        // A NaN coefficient makes the bound refuse every step.
        let nan = PowerLawLoss::fold([(f64::NAN, eta, Y), (tau, eta, Y)], k_max()).unwrap();
        assert!(nan.edge(1.0, C).is_nan());
        assert_eq!(kspace_time_step_limit_with(&nan, C, C, k_max()), 0.0);
    }
}
