#![doc = include_str!("../README.md")]

pub mod apodization;
pub mod fft;
pub mod geometry;
pub mod harmonics;
pub mod inverse_problems;
pub mod linear_algebra;
pub mod numerics;
pub mod simd_safe;

// Matrix-free linear operators and LSQR solver (Athena-backed via `linear_algebra::sparse`)
pub use linear_algebra::sparse::{solve_lsqr_matfree, LsqrConfig, MatFreeOperator, MatFreeResult};

// ============================================================================
// RE-EXPORTS FROM leto-ops (SSOT)
// ============================================================================

// Optimization (identical to leto-ops::application::optimization)
pub use leto_ops::application::optimization::{minimize, LbfgsConfig, LbfgsMemory, LbfgsResult};

// Signal processing (window functions and phase wrapping from leto-ops::application::signal)
// leto-ops 0.63 types `wrap_to_pi` over an aequitas `Angle`; kwavers-math
// keeps its established f64 seam and delegates through the quantity.
pub fn wrap_to_pi(theta: f64) -> f64 {
    *leto_ops::application::signal::wrap_to_pi(aequitas::systems::si::quantities::Angle::from_base(
        theta,
    ))
    .as_base()
}
pub use leto_ops::application::signal::{blackman, hamming, hann, kaiser, tukey};

// Statistics (from leto-ops::application::statistics)
// leto-ops 0.63 renamed `phase_error_degrees_for_correlation` to
// `phase_error_for_correlation` and typed it over an aequitas `Angle`
// (radians in base); kwavers-math keeps its established f64-in-degrees
// seam. `phase_shift_correlation_curve` is likewise typed over `Angle`
// upstream; the f64 seam wraps and unwraps.
pub fn phase_error_degrees_for_correlation(correlation: f64) -> Result<f64, String> {
    leto_ops::application::statistics::phase_error_for_correlation(correlation)
        .map(|angle| angle.in_unit::<aequitas::systems::si::units::Degree>())
}

pub fn phase_shift_correlation_curve(phase: &[f64]) -> Result<Vec<f64>, String> {
    let angles: Vec<aequitas::systems::si::quantities::Angle<f64>> = phase
        .iter()
        .map(|&p| aequitas::systems::si::quantities::Angle::from_base(p))
        .collect();
    leto_ops::application::statistics::phase_shift_correlation_curve(&angles)
}

pub use leto_ops::application::statistics::{
    normalized_rmse, nrmse, pearson, percentile_range, psnr, rmse,
    validation_psnr_from_relative_rmse,
};

// Special functions (from leto-ops::application::special)
pub use leto_ops::application::special::{erf, sinc};
pub use leto_ops::{
    j0, j1, jn, spherical_bessel_j, spherical_bessel_j_sequence, spherical_bessel_y,
};

/// Normalized jinc function, `2 J₁(x)/x`, with unit value at zero.
///
/// Uses the shared cylindrical Bessel provider and the even Taylor
/// expansion near zero. The signed result retains the phase of each lobe.
#[must_use]
pub fn jinc(x: f64) -> f64 {
    if x.abs() <= 0.01 {
        let y = x * x;
        1.0 + y * (-1.0 / 8.0 + y * (1.0 / 192.0 - y / 9216.0))
    } else {
        2.0 * j1(x) / x
    }
}

// Special Legendre polynomials (from leto-ops::application::special_legendre)
pub use leto_ops::application::special_legendre::{legendre_poly, legendre_poly_and_deriv};

// Linear algebra norms (from leto-ops::application::linalg)
pub use leto_ops::application::linalg::{
    l2_normalize, l2_normalize_into, norm, norm_l1, norm_l2, norm_max,
};

// Complex linear algebra (from leto-ops::application::linalg)
pub use leto_ops::application::linalg::{complex_inv, complex_solve};

// Apodization types for transducer arrays
pub use apodization::ApodizationType;

// Eigendecomposition (from leto-ops::application::linalg)
pub use leto_ops::application::linalg::{
    eigenvalues, hermitian_eigen_jacobi, hermitian_eigen_qr, symmetric_eigen_jacobi,
};

// Iterative solvers — LSQR now via `kwavers-math::LsqrConfig` (Athena-backed).
// The deleted `leto_ops::LsqrSolver`/`LsqrResult` are no longer re-exported;
// callers use `solve_lsqr_matfree` with `LsqrConfig` + `MatFreeOperator`.

// Sparse matrices (from leto-ops::application::sparse)
// CsrMatrix, CscMatrix, CooMatrix re-exported only where needed via fully-qualified paths

// Domain-specific sparse matrix type for BEM/FEM
pub use linear_algebra::sparse::CompressedSparseRowMatrix;

// FFT operations for signal processing
pub use fft::{Fft1d, Fft2d, Fft3d, KSpaceCalculator};

// Geometric primitives and mask generation
///
/// Re-exports core geometry functions for creating spatial masks and regions.
/// These functions match MATLAB k-Wave toolbox ergonomics.
pub use geometry::{
    make_ball,   // 3D spherical mask (MATLAB: makeBall)
    make_circle, // 2D circle outline (MATLAB: makeCircle)
    make_disc,   // 2D circular mask (MATLAB: makeDisc)
    make_line,   // Linear mask between two points (MATLAB: makeLine)
    make_sphere, // Alias for make_ball (MATLAB: makeSphere)
};

// Safe SIMD operations with runtime feature detection
pub use simd_safe::SimdOps;

#[cfg(test)]
mod tests {
    #[test]
    fn normalized_jinc_includes_axis_null_and_signed_lobes() {
        // Independent high-precision references for 2 J₁(x) / x.
        for (x, expected, tolerance) in [
            (0.0, 1.0, 0.0),
            (1e-4, 0.999_999_998_75, 1e-15),
            (1.0, 0.880_101_171_489_867, 1e-15),
            (3.831_705_970_207_512_5, 0.0, 1e-15),
            (5.135_622_301_840_683, -0.132_279_487_396_1, 1e-15),
            (8.5, 0.064_263_991_452_718_52, 1e-15),
            (40.0, 0.006_301_915_901_879_25, 1e-15),
        ] {
            let actual = super::jinc(x);
            assert!((actual - expected).abs() <= tolerance, "x={x} got {actual}");
            assert_eq!(actual, super::jinc(-x));
        }
    }

    #[test]
    fn spherical_orders_match_half_integer_references() {
        // mpmath, 100 decimal digits, sqrt(pi/(2x)) times J or Y of order n+1/2.
        for (n, x, j, y) in [
            (
                26,
                1e-6,
                6.331_034_093_497_455e-192,
                -2.980_227_913_743_344e195,
            ),
            (
                40,
                40.0,
                0.022_425_190_568_663_447,
                -0.050_888_168_299_639_72,
            ),
            (
                4,
                12.0,
                0.023_360_406_794_505_035,
                -0.083_246_868_761_752_05,
            ),
            (
                39,
                42.75,
                0.036_901_266_196_143_104,
                9.578_290_462_436_227e-6,
            ),
        ] {
            let mut orders = [0.0; 41];
            super::spherical_bessel_j_sequence(x, &mut orders);
            assert!((super::spherical_bessel_j(n, x) / j - 1.0).abs() <= 1e-12);
            assert!((orders[n] / j - 1.0).abs() <= 1e-12);
            assert!((super::spherical_bessel_y(n, x) / y - 1.0).abs() <= 1e-12);
        }
    }
}
