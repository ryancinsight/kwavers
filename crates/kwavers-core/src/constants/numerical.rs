//! Numerical constants for simulations

/// Default CFL number for stability
pub const CFL_DEFAULT: f64 = 0.3;

/// CFL safety factor for enhanced stability
/// For 3D FDTD: max stable value is 1/sqrt(3) ≈ 0.577
/// Using 0.5 for safety margin
pub const CFL_SAFETY_FACTOR: f64 = 0.5;

/// Maximum recommended CFL number
pub const CFL_MAX: f64 = 0.5;

/// Minimum grid points per wavelength
pub const MIN_POINTS_PER_WAVELENGTH: usize = 10;

/// Machine epsilon for f64
pub const MACHINE_EPSILON: f64 = f64::EPSILON;

/// Small value to prevent division by zero
pub const SMALL_VALUE: f64 = 1e-12;

/// Large value for boundary conditions
pub const LARGE_VALUE: f64 = 1e12;

/// Default smoothing parameter
pub const SMOOTHING_PARAMETER: f64 = 0.01;

// ============================================================================
// Finite Difference Coefficients
// ============================================================================

/// Second-order central difference coefficient
pub const FD2_CENTRAL_COEFF: f64 = 0.5;

/// Second-order forward difference coefficients
pub const FD2_FORWARD_COEFF: [f64; 3] = [-1.5, 2.0, -0.5];

/// Second-order backward difference coefficients
pub const FD2_BACKWARD_COEFF: [f64; 3] = [0.5, -2.0, 1.5];

/// Fourth-order central difference coefficients
pub const FD4_CENTRAL_COEFF: [f64; 5] = [1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0];

/// Fourth-order Laplacian coefficients
pub const FD4_LAPLACIAN_COEFF: [f64; 5] =
    [-1.0 / 12.0, 4.0 / 3.0, -5.0 / 2.0, 4.0 / 3.0, -1.0 / 12.0];

// ============================================================================
// PML (Perfectly Matched Layer) Parameters
// ============================================================================

/// Maximum PML absorption coefficient
pub const PML_ALPHA_MAX: f64 = 0.3;

/// PML polynomial exponent
pub const PML_EXPONENT: f64 = 2.0;

/// Default PML thickness in grid points
pub const PML_THICKNESS: usize = 20;

// ============================================================================
// WENO Scheme Constants
// ============================================================================

/// WENO epsilon to avoid division by zero
pub const WENO_EPSILON: f64 = 1e-6;

/// WENO weight for stencil 0
pub const WENO_WEIGHT_0: f64 = 0.1;

/// WENO weight for stencil 1
pub const WENO_WEIGHT_1: f64 = 0.6;

/// WENO weight for stencil 2
pub const WENO_WEIGHT_2: f64 = 0.3;

// ============================================================================
// Viscosity and Stabilization
// ============================================================================

/// Linear artificial viscosity coefficient
pub const LINEAR_VISCOSITY_COEFF: f64 = 0.06;

/// Quadratic artificial viscosity coefficient
pub const QUADRATIC_VISCOSITY_COEFF: f64 = 1.5;

/// Von Neumann-Richtmyer viscosity coefficient
pub const VON_NEUMANN_RICHTMYER_COEFF: f64 = 2.0;

/// Maximum viscosity limit to prevent over-damping
pub const MAX_VISCOSITY_LIMIT: f64 = 0.1;

// ============================================================================
// Error Thresholds
// ============================================================================

/// Interpolation error threshold
pub const INTERPOLATION_ERROR_THRESHOLD: f64 = 1e-6;

/// Conservation error threshold for mass/energy
pub const CONSERVATION_ERROR_THRESHOLD: f64 = 1e-8;

/// Energy threshold for small value cutoff
pub const ENERGY_THRESHOLD: f64 = 1e-10;

/// Amplitude threshold for small value cutoff
pub const AMPLITUDE_THRESHOLD: f64 = 1e-12;

/// Maximum pressure clamp value \[Pa\] (100 MPa)
pub const MAX_PRESSURE_CLAMP: f64 = 1e8;

// ============================================================================
// FFT and Spectral Method Constants
// ============================================================================

/// FFT k-space scaling factor (2π)
pub const FFT_K_SCALING: f64 = 2.0 * std::f64::consts::PI;

// ============================================================================
// Differential Operator Coefficients
// ============================================================================

/// Second-order backward difference interior coefficient.
///
/// The 3-point backward stencil for ∂²f/∂t² is:
/// ```text
/// (f`N` − 2·f[n-1] + f[n-2]) / Δt²
/// ```
/// The outer coefficients (+1, +1) are unity; only the middle coefficient (−2)
/// is non-unity and is written as a literal `2.0` at each use site.
/// `SECOND_ORDER_DIFF_COEFF = 1.0` is the coefficient of `f`N`` and `f[n-2]`.
pub const SECOND_ORDER_DIFF_COEFF: f64 = 1.0;

/// Third-order backward difference interior coefficient.
///
/// The 4-point backward stencil for ∂³f/∂t³ is (Pascal's triangle, 3rd row):
/// ```text
/// (f`N` − 3·f[n-1] + 3·f[n-2] − f[n-3]) / Δt³
/// ```
/// The interior coefficients ±3 come from `C(3,1) = C(3,2) = 3`.
/// The outer coefficients (±1) are written as literals at each use site.
///
/// ## Mathematical justification
///
/// The k-th backward finite difference operator `∇^k f`N`` expands as:
/// `∇^k f`N` = Σ_{j=0}^{k} (−1)^j C(k,j) f[n−j]`
///
/// For k=3: `∇³f`N` = f`N` − 3f[n-1] + 3f[n-2] − f[n-3]`, with
/// `∂³f/∂t³ ≈ ∇³f`N` / Δt³ + O(Δt)`.
///
/// Reference: LeVeque RJ (2007). Finite Difference Methods. SIAM. §2.14.
pub const THIRD_ORDER_DIFF_COEFF: f64 = 3.0;

/// Stencil coefficient (1/4)
pub const STENCIL_COEFF_1_4: f64 = 0.25;

// ============================================================================
// Heterogeneous Media Parameters
// ============================================================================

/// Heterogeneous media smoothing factor
pub const HETEROGENEOUS_SMOOTHING_FACTOR: f64 = 0.1;

/// Symmetric correction factor for heterogeneous media
pub const SYMMETRIC_CORRECTION_FACTOR: f64 = 0.5;

// ============================================================================
// Shock Detection Parameters
// ============================================================================

/// Numerical shock detection threshold for gradient-based detectors
pub const NUMERICAL_SHOCK_DETECTION_THRESHOLD: f64 = 0.1;

// ============================================================================
// Additional Numerical Constants
// ============================================================================

/// Machine epsilon alias
pub const EPSILON: f64 = f64::EPSILON;

// ============================================================================
// Performance Thresholds
// ============================================================================

/// Large grid threshold for chunked processing
pub const LARGE_GRID_THRESHOLD: usize = 1_000_000;

/// Medium grid threshold
pub const MEDIUM_GRID_THRESHOLD: usize = 100_000;

/// Threshold for enabling chunked processing
pub const CHUNKED_PROCESSING_THRESHOLD: usize = 50_000;

/// Chunk size for small grids
pub const CHUNK_SIZE_SMALL: usize = 1024;

/// Chunk size for medium grids
pub const CHUNK_SIZE_MEDIUM: usize = 4096;

/// Chunk size for large grids
pub const CHUNK_SIZE_LARGE: usize = 16384;

// ============================================================================
// Stability Limits
// ============================================================================

/// Maximum pressure limit for stability (Pa)
pub const PRESSURE_LIMIT: f64 = 1e9;

/// B/A divisor for nonlinearity calculations
pub const B_OVER_A_DIVISOR: f64 = 2.0;

/// Nonlinearity coefficient offset
pub const NONLINEARITY_COEFFICIENT_OFFSET: f64 = 1.0;

// ============================================================================
// Unit Conversion Constants
// ============================================================================

use aequitas::systems::si::{
    dimensions::{Energy, Frequency, Length, Pressure},
    units::{Centimeter, ElectronVolt, Megahertz, Megapascal, MillimeterOfMercury},
};
use aequitas::unit::LinearUnit;

/// Conversion from MHz to Hz
pub const MHZ_TO_HZ: f64 = <Megahertz as LinearUnit<Frequency>>::SCALE;

/// Conversion from MPa to Pa
pub const MPA_TO_PA: f64 = <Megapascal as LinearUnit<Pressure>>::SCALE;

/// Conversion from cm to m
pub const CM_TO_M: f64 = <Centimeter as LinearUnit<Length>>::SCALE;

/// Conventional millimetres of mercury to pascals, distinct from Torr.
pub const MMHG_TO_PA: f64 = <MillimeterOfMercury as LinearUnit<Pressure>>::SCALE;

/// Conversion factor from joules to electronvolts [eV/J].
///
/// Derived from the exact 2019 SI definition: 1 eV = 1.602 176 634 × 10⁻¹⁹ J.
///
/// Reference: BIPM SI Brochure, 9th ed. (2019), Table 4.
pub const EV_PER_JOULE: f64 = 1.0 / <ElectronVolt as LinearUnit<Energy>>::SCALE; // eV/J

/// Conversion from minutes to seconds [s/min].
///
/// Used in CEM43 thermal dose computations: the Sapareto-Dewey integral is
/// defined in minutes while simulation time steps are in seconds.
///
/// Reference: Sapareto SA, Dewey WC (1984). *Int. J. Radiat. Oncol. Biol. Phys.*
/// 10(6):787–800.
pub const SECONDS_PER_MINUTE: f64 = 60.0;

/// Seconds per hour [s/h] (exact: 60 min × 60 s/min = 3600 s).
///
/// Used for session-duration limits, hour-resolution dose tracking, and
/// time-unit boundary checks.
pub const SECONDS_PER_HOUR: f64 = 3_600.0;

/// Seconds per day [s/d] (exact: 24 h × 3600 s/h = 86 400 s).
pub const SECONDS_PER_DAY: f64 = 86_400.0;

/// 2π (exact, derived from `std::f64::consts::PI`).
///
/// Named `TWO_PI` for semantic clarity in angular-frequency and wavenumber
/// expressions (ω = TWO_PI × f, k = TWO_PI / λ).
/// Identical in value to `FFT_K_SCALING`; prefer that name in FFT contexts.
pub const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// 4π (exact, derived from `std::f64::consts::PI`).
///
/// Appears in spherical-spreading Green's functions (1/(4πr)),
/// surface-area formulas (A = 4πR²), and directivity integrals.
pub const FOUR_PI: f64 = 4.0 * std::f64::consts::PI;

/// Size of one `f64` value in bytes (IEEE 754 double-precision: 64 bits = 8 bytes).
///
/// Used in arithmetic-intensity and memory-bandwidth estimation to convert
/// grid-point counts to byte-traffic estimates without embedding the literal
/// `8.0` in analysis code.
pub const BYTES_PER_F64: f64 = 8.0;

/// Minimum points per wavelength for accurate simulation
pub const MIN_PPW: f64 = 6.0;

/// CFL safety factor alias
pub const CFL_SAFETY: f64 = CFL_SAFETY_FACTOR;

// ============================================================================
// Solver-Specific CFL Factors
// ============================================================================

/// CFL stability factor for 3D FDTD acoustic solvers (dimensionless)
///
/// For a 3D uniform-grid FDTD scheme the maximum stable CFL number is
/// 1/√3 ≈ 0.577 (Courant, Friedrichs & Lewy 1928). Using 0.3 provides a
/// ~1.9× safety margin consistent with the k-Wave toolbox default.
///
/// Distinct from `CFL_SAFETY_FACTOR` (0.5) which is the generic solver margin.
///
/// References:
/// - Treeby, B.E. & Cox, B.T. (2010). J. Biomed. Opt. 15(2), 021314.
///   DOI: 10.1117/1.3360308
/// - Courant, R., Friedrichs, K., & Lewy, H. (1928). Math. Ann. 100, 32–74.
///   DOI: 10.1007/BF01448839
pub const CFL_FACTOR_3D_FDTD: f64 = 0.3;

// ============================================================================
// Spectral Absorption Thresholds
// ============================================================================

/// Wavenumber magnitude threshold below which power-law absorption spectral
/// operators are set to zero to prevent singularity at the DC bin (rad/m).
///
/// The fractional Laplacian operators |k|^(y−2) and |k|^(y−1) diverge as
/// |k| → 0. This threshold (1e-14 rad/m) lies safely above double-precision
/// roundoff (ε_f64 ≈ 2.2e-16) while remaining negligible for any physically
/// relevant acoustic wavenumber (k_min > 1e-4 rad/m for domains > 60 μm).
///
/// Reference: Treeby, B.E. & Cox, B.T. (2010). J. Biomed. Opt. 15(2), 021314,
/// Eq. 10; k-Wave absorption_filter implementation.
pub const ABSORPTION_SINGULARITY_THRESHOLD: f64 = 1e-14;

/// Mechanical index threshold for safety
pub const MI_THRESHOLD: f64 = 1.9;

/// Energy conservation tolerance
pub const ENERGY_CONSERVATION_TOLERANCE: f64 = 1e-6;

/// Default spatial resolution (m)
pub const DEFAULT_SPATIAL_RESOLUTION: f64 = 1e-3;

/// Minimum grid spacing for stability (m)
pub const MIN_DX: f64 = 1e-6;

// ============================================================================
// Adaptive Integration Constants
// ============================================================================

/// Default absolute tolerance for adaptive integration
pub const DEFAULT_ABSOLUTE_TOLERANCE: f64 = 1e-10;

/// Default relative tolerance for adaptive integration
pub const DEFAULT_RELATIVE_TOLERANCE: f64 = 1e-6;

/// Error control exponent for step size adjustment
pub const ERROR_CONTROL_EXPONENT: f64 = 0.2;

/// Factor for half-step calculations
pub const HALF_STEP_FACTOR: f64 = 0.5;

/// Initial time step as fraction of total time
pub const INITIAL_TIME_STEP_FRACTION: f64 = 1e-6;

/// Maximum radius safety factor
pub const MAX_RADIUS_SAFETY_FACTOR: f64 = 100.0;

/// Maximum substeps allowed
pub const MAX_SUBSTEPS: usize = 1000;

/// Maximum temperature limit (K)
pub const MAX_TEMPERATURE: f64 = 1e6;

/// Maximum time step (s)
pub const MAX_TIME_STEP: f64 = 1e-6;

/// Maximum time step decrease factor
pub const MAX_TIME_STEP_DECREASE: f64 = 0.1;

/// Maximum time step increase factor
pub const MAX_TIME_STEP_INCREASE: f64 = 5.0;

/// Maximum velocity as fraction of sound speed
pub const MAX_VELOCITY_FRACTION: f64 = 0.1;

/// Minimum radius safety factor
pub const MIN_RADIUS_SAFETY_FACTOR: f64 = 0.1;

/// Minimum temperature limit (K)
pub const MIN_TEMPERATURE: f64 = 100.0;

/// Minimum numerical time step (s)
pub const MIN_NUMERICAL_TIME_STEP: f64 = 1e-15;

/// Safety factor for adaptive stepping
pub const SAFETY_FACTOR: f64 = 0.9;

// ============================================================================
// Adaptive Beamforming Constants
// ============================================================================

/// Default diagonal-loading (white-noise-gain) regularization for adaptive
/// beamformers (Capon/MVDR and their subspace variants).
///
/// Added to the sample covariance diagonal as `R + γI` to bound the white-noise
/// gain and stabilize the inverse when `R` is ill-conditioned or rank-deficient
/// (few snapshots). `1e-6` (relative to a unit-normalized covariance) is the
/// standard light-loading default; the value is a single source of truth shared
/// by every adaptive beamformer's `Default`.
///
/// Reference: Carlson (1988), IEEE Trans. Aerosp. Electron. Syst. 24(4):397–401
/// ("Covariance matrix estimation errors and diagonal loading in adaptive arrays").
pub const DEFAULT_DIAGONAL_LOADING: f64 = 1e-6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conventional_mercury_scale_matches_the_exact_fraction() {
        let expected = 26_664_477_483.0_f64 / 200_000_000.0;
        assert_eq!(MMHG_TO_PA.to_bits(), expected.to_bits());
        assert_ne!(MMHG_TO_PA.to_bits(), (101_325.0_f64 / 760.0).to_bits());
    }

    #[test]
    fn test_cfl_3d_below_theoretical_limit() {
        // Theoretical maximum stable CFL for 3D FDTD: 1/√3 ≈ 0.5774
        let cfl_max_3d = 1.0_f64 / 3.0_f64.sqrt();
        assert!(
            CFL_FACTOR_3D_FDTD < cfl_max_3d,
            "CFL_FACTOR_3D_FDTD ({}) must be below theoretical stability limit 1/√3 ({})",
            CFL_FACTOR_3D_FDTD,
            cfl_max_3d
        );
    }

    #[test]
    fn test_absorption_threshold_above_roundoff() {
        // Must be well above f64 machine epsilon (≈ 2.2e-16) to prevent
        // division-by-zero masking in |k|^(y-2) spectral operators.
        // 1e-14 >> 2.22e-16 (f64::EPSILON). Using 10× margin is sufficient to confirm
        // the threshold is safely above double-precision roundoff.
        const {
            assert!(
                ABSORPTION_SINGULARITY_THRESHOLD > f64::EPSILON * 10.0,
                "ABSORPTION_SINGULARITY_THRESHOLD must exceed 10×ε_f64"
            );
        }
    }

    #[test]
    fn test_cfl_factors_are_distinct_and_ordered() {
        // CFL_FACTOR_3D_FDTD (0.3) < CFL_SAFETY_FACTOR (0.5) < CFL_MAX (0.5)
        const {
            assert!(CFL_FACTOR_3D_FDTD < CFL_SAFETY_FACTOR);
            assert!(
                CFL_DEFAULT == CFL_FACTOR_3D_FDTD,
                "CFL_DEFAULT and CFL_FACTOR_3D_FDTD should both be 0.3"
            );
        }
    }
}
