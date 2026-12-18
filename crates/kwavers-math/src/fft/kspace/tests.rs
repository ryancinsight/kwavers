//! Wavenumber helpers and the k-space leapfrog step bound.

use super::KSpaceCalculator;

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
