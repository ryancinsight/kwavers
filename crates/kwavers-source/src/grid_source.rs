//! Grid Source Definition
//!
//! Data structures for defining sources on the computational grid.

use leto::{Array2, Array3};

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum SourceMode {
    #[default]
    Additive,
    /// Additive without k-space source correction (k-Wave `additive-no-correction`)
    AdditiveNoCorrection,
    Dirichlet, // Enforce value (hard source)
}

/// Container for grid-distributed source definitions.
///
/// Dense pressure and velocity signal rows follow the nonzero mask coordinates in k-Wave (Fortran)
/// order: x varies fastest, then y, then z, irrespective of storage strides.
/// One row broadcasts to every active point. Each nonzero mask value is a
/// signed weight, not a source-row label. Velocity components are x, y and z.
/// See [`collect_grid_source_points`] to construct data in this order.
/// For a continuous-wave velocity aperture, set `u_tone` to a coordinate-keyed
/// [`crate::GridVelocityTone`]. Its storage is independent of the number of time steps.
///
/// ```
/// use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
/// use kwavers_grid::Grid;
/// use kwavers_source::{GridSource, GridVelocityTone, SourceMode, VelocityTonePoint};
///
/// # fn main() -> kwavers_core::error::KwaversResult<()> {
/// let grid = Grid::new(8, 8, 8, 0.001, 0.001, 0.001)?;
/// let point = VelocityTonePoint {
///     position: [2, 4, 4],
///     weight: Dimensionless::from_base(1.0),
///     amplitude: [0.001, 0.0, 0.0].map(Velocity::from_base),
///     phase: [Angle::from_base(0.0); 3],
/// };
/// let source = GridSource {
///     u_tone: Some(GridVelocityTone::new(&grid, Frequency::from_base(100_000.0),
///         0..1_000_000, [point])?),
///     u_mode: SourceMode::AdditiveNoCorrection,
///     ..GridSource::default()
/// };
/// # Ok(())
/// # }
/// ```
/// Initial pressure time-derivative `dp0dt` [Pa/s] evaluated at solver
/// construction time (where `dt` is known) so PSTD can apply the exact
/// half-step time-staggering factor `cos(c₀|k|Δt/2)` and combine `dp0dt`
/// additively with an initial pressure `p0` seed.
#[derive(Clone, Debug)]
pub struct InitialPressureRate {
    pub dp0dt: Array3<f64>,
    pub rho0: f64,
    pub c0: f64,
    pub stagger_half_step: bool,
}

#[derive(Default, Clone, Debug)]
pub struct GridSource {
    // Initial conditions
    pub p0: Option<Array3<f64>>,
    pub u0: Option<(Array3<f64>, Array3<f64>, Array3<f64>)>,
    /// Deferred initial pressure time-derivative (`dp/dt|_{t=0}`), evaluated
    /// inside solver construction with exact `cos(c₀|k|Δt/2)` time staggering.
    pub dp0dt: Option<InitialPressureRate>,

    // Time varying pressure source
    // If p_mask is defined, p_signal must be defined
    pub p_mask: Option<Array3<f64>>,
    pub p_signal: Option<Array2<f64>>, // [num_sources, time_steps]
    pub p_mode: SourceMode,

    // Time varying velocity source
    pub u_mask: Option<Array3<f64>>,
    pub u_signal: Option<Array3<f64>>, // [3, num_sources, time_steps]
    pub u_mode: SourceMode,
    /// Optional explicit per-axis activity flags `[ux, uy, uz]` matching
    /// k-Wave's `ux_source_flag`/`uy_source_flag`/`uz_source_flag`.
    /// When `Some`, only axes flagged `true` overwrite the velocity field in
    /// `Dirichlet` mode (so an explicit all-zero component acts as a rigid
    /// wall while absent components evolve freely). When `None`, solvers infer
    /// activity from nonzero samples of `u_signal` (or default to `[true; 3]`
    /// for procedural `u_tone`).
    pub u_active_components: Option<[bool; 3]>,
    /// Coordinate-keyed procedural alternative to the paired dense mask and signal.
    pub u_tone: Option<crate::GridVelocityTone>,
}

impl GridSource {
    #[must_use]
    pub fn new_empty() -> Self {
        Self::default()
    }

    /// Construct a [`GridSource`] carrying an irrotational initial particle velocity
    /// `u0` derived spectrally from an initial pressure time-derivative `dp0dt` [Pa/s].
    ///
    /// Solves `∇·u₀ = −dp0dt / (ρ₀ c₀²)` in Fourier space (setting the DC mode to zero).
    /// When `stagger_half_step` is `true`, each component `u_m` is shifted by `+d_m/2`
    /// onto k-Wave's staggered velocity grid.
    #[must_use]
    pub fn from_dp0dt(
        dp0dt: &Array3<f64>,
        spacing: [f64; 3],
        rho0: f64,
        c0: f64,
        stagger_half_step: bool,
    ) -> Self {
        let u0 = dp0dt_to_initial_velocity(dp0dt, spacing, rho0, c0, stagger_half_step);
        Self {
            u0: Some(u0),
            ..Self::default()
        }
    }

    /// Typed [`aequitas`] wrapper for [`Self::from_dp0dt`].
    #[must_use]
    pub fn from_dp0dt_typed(
        dp0dt: &Array3<f64>,
        spacing: [aequitas::systems::si::quantities::Length<f64>; 3],
        rho0: aequitas::systems::si::quantities::MassDensity<f64>,
        c0: aequitas::systems::si::quantities::Velocity<f64>,
        stagger_half_step: bool,
    ) -> Self {
        Self::from_dp0dt(
            dp0dt,
            spacing.map(|d| d.into_base()),
            rho0.into_base(),
            c0.into_base(),
            stagger_half_step,
        )
    }
}

/// Convert an initial pressure time-derivative `dp0dt` [Pa/s] into an irrotational
/// initial particle velocity `(ux0, uy0, uz0)` [m/s] satisfying
/// `∇·u₀ = −dp0dt / (ρ₀ c₀²)`.
///
/// Reuses a single complex scratch volume across all three inverse FFTs (1 forward
/// FFT + 3 in-place-buffer inverse FFTs).
#[must_use]
pub fn dp0dt_to_initial_velocity(
    dp0dt: &Array3<f64>,
    spacing: [f64; 3],
    rho0: f64,
    c0: f64,
    stagger_half_step: bool,
) -> (Array3<f64>, Array3<f64>, Array3<f64>) {
    dp0dt_to_initial_velocity_with_dt(dp0dt, spacing, rho0, c0, stagger_half_step, None)
}

/// Variant of [`dp0dt_to_initial_velocity`] that additionally applies the
/// half-step time-staggering factor `cos(c₀|k|Δt/2)` when `dt` is `Some(dt)`,
/// placing `u` at `t = −Δt/2` for PSTD's staggered leapfrog start (kwavers#1579).
#[must_use]
pub fn dp0dt_to_initial_velocity_with_dt(
    dp0dt: &Array3<f64>,
    spacing: [f64; 3],
    rho0: f64,
    c0: f64,
    stagger_half_step: bool,
    dt: Option<f64>,
) -> (Array3<f64>, Array3<f64>, Array3<f64>) {
    use eunomia::Complex64;
    use kwavers_math::fft::{fft_3d_array, ifft_3d_array_into, KSpaceCalculator};

    let shape = dp0dt.shape();
    let [nx, ny, nz] = shape;
    let inv_bulk = 1.0 / (rho0 * c0 * c0);
    let half_c_dt = dt.map(|step| 0.5 * c0 * step);

    let kx = KSpaceCalculator::generate_k_vector(nx, spacing[0]);
    let ky = KSpaceCalculator::generate_k_vector(ny, spacing[1]);
    let kz = KSpaceCalculator::generate_k_vector(nz, spacing[2]);

    let dp0dt_hat = fft_3d_array(dp0dt);
    let mut work = Array3::<Complex64>::zeros(shape);

    let mut compute_axis = |axis: usize| -> Array3<f64> {
        let mut out = Array3::<f64>::zeros(shape);
        let d_axis = spacing[axis];
        for i in 0..nx {
            let kxi = kx[i];
            for j in 0..ny {
                let kyj = ky[j];
                let kxy2 = kxi * kxi + kyj * kyj;
                for k in 0..nz {
                    let kzk = kz[k];
                    let k2 = kxy2 + kzk * kzk;
                    if k2 <= 0.0 {
                        work[[i, j, k]] = Complex64::new(0.0, 0.0);
                        continue;
                    }
                    let km = match axis {
                        0 => kxi,
                        1 => kyj,
                        _ => kzk,
                    };
                    let mut factor = Complex64::new(0.0, km * inv_bulk / k2);
                    if stagger_half_step {
                        let phase = 0.5 * km * d_axis;
                        factor *= Complex64::new(phase.cos(), phase.sin());
                    }
                    if let Some(hcdt) = half_c_dt {
                        factor *= (hcdt * k2.sqrt()).cos();
                    }
                    work[[i, j, k]] = dp0dt_hat[[i, j, k]] * factor;
                }
            }
        }
        ifft_3d_array_into(&mut work, &mut out);
        out
    };

    let ux = compute_axis(0);
    let uy = compute_axis(1);
    let uz = compute_axis(2);
    (ux, uy, uz)
}

/// Collect active mask voxels with weights in k-Wave order (first axis fastest).
#[inline]
#[must_use]
pub fn collect_grid_source_points(mask: &Array3<f64>) -> Vec<(usize, usize, usize, f64)> {
    let [nx, ny, nz] = mask.shape();
    let mut indices = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let val = mask[[i, j, k]];
                if val != 0.0 {
                    indices.push((i, j, k, val));
                }
            }
        }
    }
    indices
}

/// Per-source-point velocity-source scale `2·c₀·Δt/Δα` along one axis.
///
/// For an additive velocity source on a leapfrog grid the per-step injection
/// that reproduces the canonical analytical mass-flow boundary condition is
/// `u_α(x_s, t_n) ← u_α(x_s, t_n) + (2·c₀(x_s)·Δt/Δα) · u_α^src(t_n)`,
/// matching `kwave/solvers/kspace_solver.py` (`scale = 2 * c0_src * dt / di`)
/// and the C++ k-Wave binary's `velocity_source_input` term. `Dirichlet`
/// mode is normalised differently (replacement, not addition), so its scale
/// is fixed at 1.0 and the user-supplied signal is the velocity itself.
///
/// This is the one owner of the formula: the CPU FDTD source handler and the
/// GPU PSTD schedule assembly both call it, so the providers cannot drift.
#[must_use]
pub fn velocity_source_scale(sound_speed: f64, dt: f64, spacing: f64, mode: SourceMode) -> f64 {
    match mode {
        SourceMode::Dirichlet => 1.0,
        SourceMode::Additive | SourceMode::AdditiveNoCorrection => 2.0 * sound_speed * dt / spacing,
    }
}

#[cfg(test)]
mod tests {
    use super::{velocity_source_scale, SourceMode};

    #[test]
    fn additive_scale_matches_the_k_wave_quotient() {
        assert_eq!(
            velocity_source_scale(1500.0, 1e-7, 1e-3, SourceMode::Additive),
            0.3
        );
        assert_eq!(
            velocity_source_scale(1500.0, 1e-7, 1e-3, SourceMode::AdditiveNoCorrection),
            0.3
        );
    }

    #[test]
    fn dirichlet_scale_is_unity_whatever_the_grid() {
        assert_eq!(
            velocity_source_scale(1500.0, 1e-7, 1e-3, SourceMode::Dirichlet),
            1.0
        );
        assert_eq!(
            velocity_source_scale(0.0, 0.0, 1.0, SourceMode::Dirichlet),
            1.0
        );
    }

    #[test]
    fn dp0dt_to_initial_velocity_satisfies_spectral_divergence() {
        use super::dp0dt_to_initial_velocity;
        use eunomia::Complex64;
        use kwavers_math::fft::{fft_3d_array, KSpaceCalculator};
        use leto::Array3;
        use std::f64::consts::PI;

        let [nx, ny, nz] = [16usize, 8, 8];
        let spacing = [1e-3_f64, 1e-3, 1e-3];
        let rho0 = 1000.0;
        let c0 = 1500.0;
        let amp = 5e6;

        let mut dp0dt = Array3::<f64>::zeros([nx, ny, nz]);
        for i in 0..nx {
            let x = 2.0 * PI * (i as f64) / (nx as f64);
            for j in 0..ny {
                let y = 2.0 * PI * (j as f64) / (ny as f64);
                for k in 0..nz {
                    dp0dt[[i, j, k]] = amp * x.sin() * y.cos();
                }
            }
        }

        let (ux, uy, uz) = dp0dt_to_initial_velocity(&dp0dt, spacing, rho0, c0, false);
        let kx = KSpaceCalculator::generate_k_vector(nx, spacing[0]);
        let ky = KSpaceCalculator::generate_k_vector(ny, spacing[1]);
        let kz = KSpaceCalculator::generate_k_vector(nz, spacing[2]);

        let ux_hat = fft_3d_array(&ux);
        let uy_hat = fft_3d_array(&uy);
        let uz_hat = fft_3d_array(&uz);
        let dp_hat = fft_3d_array(&dp0dt);

        let inv_bulk = 1.0 / (rho0 * c0 * c0);
        let mut max_err = 0.0_f64;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let div_hat = Complex64::new(0.0, kx[i]) * ux_hat[[i, j, k]]
                        + Complex64::new(0.0, ky[j]) * uy_hat[[i, j, k]]
                        + Complex64::new(0.0, kz[k]) * uz_hat[[i, j, k]];
                    let expected = -dp_hat[[i, j, k]] * inv_bulk;
                    max_err = max_err.max((div_hat - expected).norm());
                }
            }
        }
        let scale = amp * inv_bulk * ((nx * ny * nz) as f64);
        assert!(
            max_err < 1e-11 * scale,
            "spectral divergence mismatch: max_err={max_err}, scale={scale}"
        );
    }
}
