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

/// Container for grid-distributed source definitions
#[derive(Default, Clone, Debug)]
pub struct GridSource {
    // Initial conditions
    pub p0: Option<Array3<f64>>,
    pub u0: Option<(Array3<f64>, Array3<f64>, Array3<f64>)>,

    // Time varying pressure source
    // If p_mask is defined, p_signal must be defined
    pub p_mask: Option<Array3<f64>>,
    pub p_signal: Option<Array2<f64>>, // [num_sources, time_steps]
    pub p_mode: SourceMode,

    // Time varying velocity source
    pub u_mask: Option<Array3<f64>>,
    pub u_signal: Option<Array3<f64>>, // [3, num_sources, time_steps]
    pub u_mode: SourceMode,
}

impl GridSource {
    #[must_use]
    pub fn new_empty() -> Self {
        Self::default()
    }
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

/// k-Wave additive pressure scale from pascals to one split-density component.
///
/// `2·Δt / (N·c₀·Δx)` is the per-step density increment (kg/m³) added to each
/// of the `components` active density arrays. `components` is the grid's active
/// axis count ([`kwavers_grid::Grid::dimensionality`]). Dirichlet replacement
/// is not a mass source and does not use this scale.
///
/// This is the one owner of the quotient: the CPU source handler, the dynamic
/// mass-source scale, and the GPU pressure schedule all call it.
#[must_use]
pub const fn pressure_density_source_scale(
    sound_speed: f64,
    dt: f64,
    spacing: f64,
    components: f64,
) -> f64 {
    2.0 * dt / (components * sound_speed * spacing)
}

/// Pressure change from one per-component density increment.
///
/// StandardPSTD adds `density_increment` to every active split-density
/// component and the linear equation of state multiplies their sum by `c₀²`
/// (`p = c₀² Σρ`). The product is `components · c₀² · density_increment`.
#[must_use]
pub const fn split_density_source_pressure(
    density_increment: f64,
    components: f64,
    sound_speed: f64,
) -> f64 {
    components * sound_speed * sound_speed * density_increment
}

/// Leapfrog forcing of an additive mass source.
///
/// The mass source enters the second-order wave equation as `∂S_M/∂t`
/// (k-Wave user manual, Eq. 2.9), so the pressure recurrence adds the
/// difference of consecutive pressure equivalents. An additive source
/// therefore injects the increment of the waveform, not the waveform itself.
#[must_use]
pub const fn mass_source_pressure_increment(current: f64, previous: f64) -> f64 {
    current - previous
}

#[cfg(test)]
mod tests {
    use super::{
        mass_source_pressure_increment, pressure_density_source_scale,
        split_density_source_pressure, velocity_source_scale, SourceMode,
    };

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
    fn pressure_density_scale_is_the_k_wave_quotient() {
        // 2·Δt / (N·c₀·Δx) with every factor a power of two: 2·4 / (2·2·2) = 1.
        assert_eq!(pressure_density_source_scale(2.0, 4.0, 2.0, 2.0), 1.0);
    }

    #[test]
    fn split_density_pressure_counts_every_component() {
        // N·c₀²·ρ = 2·2²·0.5 = 4. One component would be half of that.
        assert_eq!(split_density_source_pressure(0.5, 2.0, 2.0), 4.0);
        assert_eq!(split_density_source_pressure(0.5, 1.0, 2.0), 2.0);
    }

    #[test]
    fn mass_source_increment_is_the_backward_difference() {
        assert_eq!(mass_source_pressure_increment(4.0, 1.0), 3.0);
        assert_eq!(mass_source_pressure_increment(0.0, 4.0), -4.0);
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
}
