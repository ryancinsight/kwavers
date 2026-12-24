//! FDTD solver configuration

use crate::geometry::SolverGeometry;
use kwavers_core::constants::numerical::CFL_SAFETY_FACTOR;
use kwavers_core::constants::REFERENCE_FREQUENCY_HZ;
use kwavers_core::error::{KwaversResult, MultiError, ValidationError};
use kwavers_math::fft::ReferenceSoundSpeed;
use kwavers_medium::absorption::power_law::power_law_db_cm_to_np_m;
use leto::Array3;
use serde::{Deserialize, Serialize};

/// Spatial derivative mode for the FDTD solver.
///
/// Controls whether pressure/velocity gradients are computed via finite
/// differences (the classical FDTD method) or via spectral FFT operators
/// with temporal κ correction (the k-space corrected FDTD method).
///
/// ## Comparison
///
/// | Mode       | Phase-velocity error       | Cost per step     |
/// |------------|---------------------------|-------------------|
/// | `None`     | O(kΔx)² — grows to Nyquist | low (stencil ops) |
/// | `Spectral` | 0 (machine precision)      | +2 FFT pairs/step |
///
/// ## When to use `Spectral`
///
/// - Simulations where numerical dispersion affects results (e.g. long
///   propagation distances, high frequencies, parity comparisons with k-Wave)
/// - Reducing SOLVER_TOLERANCES for parity tests
///
/// ## Limitation
///
/// `Spectral` mode is incompatible with CPML boundary corrections because
/// CPML operates on finite-difference gradients. When `Spectral` is active,
/// CPML gradient corrections are silently bypassed. Use this mode without
/// CPML, or with a simpler multiplicative PML.
///
/// **Reference**: Treeby, B.E. & Cox, B.T. (2010). J. Biomed. Opt. 15(2),
/// 021314. doi:10.1117/1.3360308 (§II.A, k-space corrected FDTD)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub enum KSpaceCorrectionMode {
    /// Classical finite-difference stencils (2nd/4th/6th order). Default.
    #[default]
    None,
    /// Spectral FFT-based gradients + temporal κ correction (k-Wave equivalent).
    Spectral,
}

/// Absorption model for the FDTD pressure update.
///
/// A two-variant enum rather than a flag plus loose parameters: the parameters
/// are meaningless without the model, and the lossless case must carry none.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum FdtdAbsorption {
    /// No absorption. The pressure update uses the lossless modulus `rho_0*c_0^2`
    /// and allocates no memory fields.
    #[default]
    Lossless,
    /// Heterogeneous power-law absorption `alpha_0(x)*(f/f_ref)^gamma(x)`,
    /// realized by relaxation memory variables fitted to the medium's own
    /// coefficient **and exponent** fields.
    ///
    /// Costs one auxiliary field per arm per voxel, so `relaxation_arms` is the
    /// memory knob: three optimized arms reproduce a decade-wide power law to
    /// about 0.2 %, and two to about 2 %.
    PowerLawRelaxation {
        /// Frequency at which the medium's `alpha_0` is quoted \[Hz].
        reference_frequency_hz: f64,
        /// Lower edge of the band the power law must hold over \[Hz].
        band_min_hz: f64,
        /// Upper edge of the band the power law must hold over \[Hz].
        band_max_hz: f64,
        /// Relaxation arms, i.e. memory fields per voxel.
        relaxation_arms: usize,
        /// A run-level power law that replaces the medium's `α₀(x)` and
        /// `y(x)` at every voxel, or `None` to fit the medium's own fields.
        #[serde(default)]
        uniform: Option<UniformPowerLaw>,
    },
    /// Power-law absorption realized by SPLAT (Pinton 2026): a
    /// stateless spatial filter applied to the pressure once per
    /// step, calibrated per material over the band by
    /// `kwavers_medium::absorption::splat` with automated variant
    /// selection (`SplatVariant::Auto`).
    ///
    /// Costs **zero** persistent full-grid fields — against one per
    /// relaxation arm — and in exchange gives up causal
    /// (Kramers–Krönig) dispersion: the filter is zero-phase. The
    /// band must span at most one octave. SPLAT's modulus stays the
    /// lossless `rho_0*c_0^2`; the loss lives entirely in the filter.
    /// CPU staggered path only: GPU acceleration, the k-space
    /// correction, the nonlinear update, and Yoshida4 time stepping
    /// are refused at construction while this variant is selected.
    Splat {
        /// Lower edge of the calibration band \[Hz].
        band_min_hz: f64,
        /// Upper edge of the calibration band \[Hz]
        /// (`band_max_hz / band_min_hz ≤ 2`).
        band_max_hz: f64,
    },
}

/// Spatial derivative operator for the staggered FDTD path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FdtdDerivative {
    /// Classical staggered Taylor stencils (2nd/4th/6th/8th order by
    /// `spatial_order`), via `leto_ops::StaggeredLeapfrog3D`. The
    /// default, and the only choice on non-Cartesian geometry.
    #[default]
    Taylor,
    /// Dispersion-relation-preserving stencils (Pinton 2026): the
    /// coefficient set is selected at construction from the shipped
    /// tables by grid dimension and Courant-ratio zone, and its
    /// Eq. (12) stability constraint is checked against the run's
    /// own `r` before the first step. Requires the staggered grid,
    /// Cartesian geometry, and uniform spacing; the set's dimension
    /// is checked against the grid's effective dimension at
    /// construction — a mismatched set is a sound-speed bias, not a
    /// rounding difference (see `kwavers_grid::operators::drp`).
    Drp,
}

impl FdtdAbsorption {
    /// The run-level power law that outranks the medium's fields, if any.
    #[must_use]
    pub const fn uniform_power_law(&self) -> Option<UniformPowerLaw> {
        match *self {
            Self::PowerLawRelaxation { uniform, .. } => uniform,
            Self::Lossless | Self::Splat { .. } => None,
        }
    }
}

/// A power law `α(f) = α₀·(f / 1 MHz)^y` applied uniformly at every voxel.
///
/// This is k-Wave's scalar `medium.alpha_coeff` / `medium.alpha_power` set on
/// the run, with the same meaning as the PSTD solver's
/// `AbsorptionMode::PowerLaw { alpha_coeff: Some(_), .. }`: the caller's
/// coefficient and exponent apply together at every voxel and outrank the
/// medium, so FDTD and PSTD realise the same power law for the same request
/// (Treeby & Cox 2010, JASA 127(5), Eq. 9 for the law; ADR 120 for the rule
/// that coefficient and exponent resolve from one owner).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UniformPowerLaw {
    /// Prefactor `α₀` \[dB/(MHz^y·cm)], k-Wave's unit.
    pub alpha_coeff_db: f64,
    /// Exponent `y` (dimensionless).
    pub alpha_power: f64,
}

impl UniformPowerLaw {
    /// The prefactor in the medium's SI convention, Np·m⁻¹ at 1 MHz — the unit
    /// of `MaterialFields::alpha0`.
    #[must_use]
    pub fn alpha0_np_m(&self) -> f64 {
        power_law_db_cm_to_np_m(
            self.alpha_coeff_db,
            self.alpha_power,
            REFERENCE_FREQUENCY_HZ,
        )
    }
}

/// FDTD solver configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FdtdConfig {
    /// Spatial derivative order (2, 4, or 6)
    pub spatial_order: usize,
    /// Use staggered grid (Yee cell)
    pub staggered_grid: bool,
    /// CFL safety factor (typically 0.3 for 3D FDTD)
    pub cfl_factor: f64,
    /// Enable subgridding for local refinement
    pub subgridding: bool,
    /// Subgridding refinement factor
    pub subgrid_factor: usize,
    /// Enable GPU acceleration (requires "gpu" feature)
    pub enable_gpu_acceleration: bool,
    /// Spatial derivative mode: finite-difference stencil (default) or
    /// spectral k-space corrected operators.
    pub kspace_correction: KSpaceCorrectionMode,

    /// Enable Westervelt nonlinear acoustic propagation.
    ///
    /// Adds the first-order pressure-rate term `(β/(ρ₀c₀²)) · ∂(p²)/∂t`.
    /// Each pressure sub-step uses the pressure snapshot taken before its
    /// linear update.
    ///
    /// **Reference**: Westervelt (1963), J. Acoust. Soc. Am. 35(4), 535–537.
    pub enable_nonlinear: bool,

    // Parity fields
    /// Number of time steps
    pub nt: usize,
    /// Time step size (s)
    pub dt: f64,
    /// Data recording options
    pub sensor_mask: Option<Array3<bool>>,
    /// Spatial coordinate geometry (Cartesian 3-D or axisymmetric cylindrical).
    pub geometry: SolverGeometry,

    /// Absorption model applied in the pressure update.
    #[serde(default)]
    pub absorption: FdtdAbsorption,

    /// Spatial derivative operator for the staggered path.
    #[serde(default)]
    pub derivative: FdtdDerivative,

    /// Time-integration scheme.
    #[serde(default)]
    pub temporal_scheme: TemporalScheme,

    /// Reference sound speed `c_ref` of the spectral κ operators (k-Wave
    /// `medium.sound_speed_ref`), read when `kspace_correction` is
    /// `Spectral`; the default is the maximum of `c0`, as in PSTD (#1865).
    #[serde(default)]
    pub reference_sound_speed: ReferenceSoundSpeed,
}

/// How the solver advances in time.
///
/// Fullwave 2.5 runs fourth order in space *and* time; kwavers matched the
/// spatial order first, and this closes the temporal half (KW-SOL-092).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TemporalScheme {
    /// Staggered leapfrog: one velocity update then one pressure update per
    /// step. Second-order accurate in time, and the cheapest step available.
    #[default]
    Leapfrog,

    /// Yoshida's symmetric triple composition for conservative propagation.
    ///
    /// # What it composes, and why not the plain step
    ///
    /// Yoshida composition reaches fourth order only when the method it
    /// composes is **self-adjoint**. The plain step is kick-then-drift, whose
    /// adjoint is drift-then-kick, so composing *that* would not gain an order.
    /// Each sub-step is therefore the symmetric `K(h/2) D(h) K(h/2)` -
    /// half-velocity, full-pressure, half-velocity - which is Stormer-Verlet
    /// and self-adjoint.
    ///
    /// The propagation must be reversible: this requires a linear,
    /// lossless, staggered finite-difference CPU solver with no C-PML memory. Use
    /// [`Self::Leapfrog`] for absorption, C-PML or Westervelt correction.
    /// Fourth-order convergence is for smooth, unforced evolution. Prescribed
    /// sources still run once outside the signed stages and do not inherit
    /// the unforced method's temporal order.
    ///
    /// # What it costs
    ///
    /// Three sub-steps per step, and the central Yoshida weight is negative with
    /// `|w0| ~ 1.7025`, so the largest sub-step is that much longer than `dt`
    /// and the stable step shrinks by the same factor. Roughly five times the
    /// work per unit simulated time, bought back by error falling as `dt^4`
    /// rather than `dt^2`.
    Yoshida4,
}

impl Default for FdtdConfig {
    fn default() -> Self {
        Self {
            spatial_order: 4,
            staggered_grid: true,
            cfl_factor: CFL_SAFETY_FACTOR,
            subgridding: false,
            subgrid_factor: 2,
            enable_gpu_acceleration: false,
            kspace_correction: KSpaceCorrectionMode::None,
            enable_nonlinear: false,
            nt: 1000,
            dt: 1e-7,
            sensor_mask: None,
            geometry: SolverGeometry::Cartesian3D,
            absorption: FdtdAbsorption::Lossless,
            derivative: FdtdDerivative::Taylor,
            temporal_scheme: TemporalScheme::Leapfrog,
            reference_sound_speed: ReferenceSoundSpeed::Max,
        }
    }
}

impl FdtdConfig {
    // Public configurations remain mutable; construction and stepping both
    // enforce the non-stateful part of the signed-stage contract.
    pub(crate) fn validate_yoshida_propagation(&self) -> KwaversResult<()> {
        if self.temporal_scheme != TemporalScheme::Yoshida4 {
            return Ok(());
        }
        for (incompatible, feature) in [
            (!self.staggered_grid, "collocated rigid-wall projection"),
            (self.enable_nonlinear, "Westervelt nonlinear correction"),
            (self.enable_gpu_acceleration, "GPU accelerator callbacks"),
            (
                self.kspace_correction == KSpaceCorrectionMode::Spectral,
                "spectral rigid-wall projection",
            ),
        ] {
            if incompatible {
                return Err(Self::yoshida_incompatible(feature));
            }
        }
        Ok(())
    }

    /// The GPU accelerator replaces the pressure update with an external
    /// callback while the spectral path keeps its κ-corrected velocity
    /// update. The k-space bound `2/(c_ref·k_max)·asin(c_ref/c_max)` (Treeby &
    /// Cox 2010; k-Wave `checkStability.m`) describes only the pure spectral
    /// pair, so the mixed scheme has no stability analysis; refuse it (#1853).
    pub(crate) fn validate_gpu_propagation(&self) -> KwaversResult<()> {
        if self.enable_gpu_acceleration && self.kspace_correction == KSpaceCorrectionMode::Spectral
        {
            return Err(ValidationError::FieldValidation {
                field: "enable_gpu_acceleration".to_owned(),
                value: "true".to_owned(),
                constraint: "GPU pressure callbacks are not covered by the k-space stability \
                             bound; use KSpaceCorrectionMode::None or the CPU path"
                    .to_owned(),
            }
            .into());
        }
        Ok(())
    }

    pub(crate) fn yoshida_incompatible(feature: &str) -> kwavers_core::error::KwaversError {
        ValidationError::FieldValidation {
            field: "temporal_scheme".to_owned(),
            value: "Yoshida4".to_owned(),
            constraint: format!(
                "Yoshida4 requires reversible propagation; {feature} requires TemporalScheme::Leapfrog"
            ),
        }
        .into()
    }

    /// Validate.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn validate(&self) -> KwaversResult<()> {
        let mut multi_error = MultiError::new();

        if let Err(error) = self.validate_yoshida_propagation() {
            multi_error.add(error);
        }
        if let Err(error) = self.validate_gpu_propagation() {
            multi_error.add(error);
        }

        if let FdtdAbsorption::PowerLawRelaxation {
            reference_frequency_hz,
            band_min_hz,
            band_max_hz,
            relaxation_arms,
            uniform,
        } = self.absorption
        {
            let uniform_ok = uniform.is_none_or(|law| {
                law.alpha_coeff_db.is_finite()
                    && law.alpha_coeff_db >= 0.0
                    && law.alpha_power.is_finite()
            });
            let ok = uniform_ok
                && reference_frequency_hz.is_finite()
                && reference_frequency_hz > 0.0
                && band_min_hz.is_finite()
                && band_max_hz.is_finite()
                && band_min_hz > 0.0
                && band_max_hz > band_min_hz
                && relaxation_arms >= 1;
            if !ok {
                multi_error.add(
                    ValidationError::FieldValidation {
                        field: "absorption".to_owned(),
                        value: format!("{:?}", self.absorption),
                        constraint: "requires 0 < band_min < band_max, f_ref > 0, arms >= 1, \
                                     and a finite uniform alpha_coeff >= 0 and alpha_power"
                            .to_owned(),
                    }
                    .into(),
                );
            }
        }

        // Validate spatial order. The staggered path derives its Courant limit
        // from the stencil coefficients and so supports 8; the collocated path
        // is bounded by its tabulated limits, which stop at 6.
        let allowed: &[usize] = if self.staggered_grid {
            &[2, 4, 6, 8]
        } else {
            &[2, 4, 6]
        };
        if !allowed.contains(&self.spatial_order) {
            multi_error.add(
                ValidationError::FieldValidation {
                    field: "spatial_order".to_owned(),
                    value: self.spatial_order.to_string(),
                    constraint: if self.staggered_grid {
                        "Must be 2, 4, 6, or 8 on the staggered grid".to_owned()
                    } else {
                        "Must be 2, 4, or 6 on the collocated grid".to_owned()
                    },
                }
                .into(),
            );
        }

        // Validate CFL factor.
        //
        // The von Neumann stability limit for 3D second-order FDTD is
        //   CFL_max = 1/√3  (Courant, Friedrichs & Lewy 1928)
        // Using the exact floating-point constant avoids off-by-ε rejection of
        // values at the boundary (e.g. property-based tests that generate values
        // in (0, 1/√3]).
        const CFL_MAX_3D: f64 = 0.577_350_269_189_625_8; // 1/√3, 16 significant digits
        if self.cfl_factor <= 0.0 || self.cfl_factor > CFL_MAX_3D {
            multi_error.add(
                ValidationError::FieldValidation {
                    field: "cfl_factor".to_owned(),
                    value: self.cfl_factor.to_string(),
                    constraint: format!("Must be in (0, {CFL_MAX_3D}] for 3D stability (1/√3)"),
                }
                .into(),
            );
        }

        // Validate subgridding
        if self.subgridding && self.subgrid_factor < 2 {
            multi_error.add(
                ValidationError::FieldValidation {
                    field: "subgrid_factor".to_owned(),
                    value: self.subgrid_factor.to_string(),
                    constraint: "Must be >= 2".to_owned(),
                }
                .into(),
            );
        }

        multi_error.into_result()
    }
}
