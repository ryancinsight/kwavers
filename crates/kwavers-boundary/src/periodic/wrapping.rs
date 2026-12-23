use leto::{Array3, ArrayViewMut3};

use crate::traits::{BoundaryCondition, BoundaryDirections, BoundaryFieldType, PeriodicBoundary};
use kwavers_core::error::{validation::ValidationError, KwaversError, KwaversResult};
use kwavers_grid::topology::GridTopology;
use kwavers_math::fft::Complex64;

use super::{PeriodicBoundaryCondition, PeriodicConfig};

/// Return the exact real Bloch factor (`+1.0` or `-1.0`) for half-turn phases.
///
/// Arbitrary Bloch–Floquet shifts `exp(±iφ)` are unitary on complex fields and
/// cannot be represented on a single real field without losing energy (e.g.
/// multiplying by `cos(φ)` attenuates every wrap-around and turns `φ = π/2` into
/// a reflecting wall).
fn real_bloch_scale(phase: f64, axis: char) -> KwaversResult<f64> {
    let sin_p = phase.sin();
    if sin_p.abs() > 1e-12 {
        return Err(KwaversError::Validation(
            ValidationError::ConstraintViolation {
                message: format!(
                    "Real-valued Bloch periodic boundary on {axis}-axis only supports phases \
                     congruent to 0 or π (got {phase} rad); use apply_complex_spatial for \
                     arbitrary unitary exp(±iφ) shifts"
                ),
            },
        ));
    }
    Ok(if phase.cos() >= 0.0 { 1.0 } else { -1.0 })
}

impl PeriodicBoundaryCondition {
    /// New.
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn new(config: PeriodicConfig) -> KwaversResult<Self> {
        config.validate()?;

        let active_directions = BoundaryDirections {
            x_min: config.periodic_x,
            x_max: config.periodic_x,
            y_min: config.periodic_y,
            y_max: config.periodic_y,
            z_min: config.periodic_z,
            z_max: config.periodic_z,
        };

        Ok(Self {
            config,
            active_directions,
        })
    }

    /// Apply periodic wrapping in x direction on a real field.
    ///
    /// Standard: `p[0,j,k] = p[nx-2,j,k]`, `p[nx-1,j,k] = p[1,j,k]`.
    /// Anti-periodic (`φ ≡ π mod 2π`): multiplied by `-1`.
    pub(super) fn wrap_x(&self, mut field: ArrayViewMut3<f64>) -> KwaversResult<()> {
        if !self.config.periodic_x {
            return Ok(());
        }

        let nx = field.shape()[0];
        if nx < 2 {
            return Ok(());
        }
        let scale = real_bloch_scale(self.config.bloch_phase[0], 'x')?;

        for j in 0..field.shape()[1] {
            for k in 0..field.shape()[2] {
                field[[0, j, k]] = field[[nx - 2, j, k]] * scale;
                field[[nx - 1, j, k]] = field[[1, j, k]] * scale;
            }
        }
        Ok(())
    }

    pub(super) fn wrap_y(&self, mut field: ArrayViewMut3<f64>) -> KwaversResult<()> {
        if !self.config.periodic_y {
            return Ok(());
        }

        let ny = field.shape()[1];
        if ny < 2 {
            return Ok(());
        }
        let scale = real_bloch_scale(self.config.bloch_phase[1], 'y')?;

        for i in 0..field.shape()[0] {
            for k in 0..field.shape()[2] {
                field[[i, 0, k]] = field[[i, ny - 2, k]] * scale;
                field[[i, ny - 1, k]] = field[[i, 1, k]] * scale;
            }
        }
        Ok(())
    }

    pub(super) fn wrap_z(&self, mut field: ArrayViewMut3<f64>) -> KwaversResult<()> {
        if !self.config.periodic_z {
            return Ok(());
        }

        let nz = field.shape()[2];
        if nz < 2 {
            return Ok(());
        }
        let scale = real_bloch_scale(self.config.bloch_phase[2], 'z')?;

        for i in 0..field.shape()[0] {
            for j in 0..field.shape()[1] {
                field[[i, j, 0]] = field[[i, j, nz - 2]] * scale;
                field[[i, j, nz - 1]] = field[[i, j, 1]] * scale;
            }
        }
        Ok(())
    }

    /// Apply unitary Bloch–Floquet periodic wrapping to a complex field:
    /// `ghost_left = p[n-2] * exp(-iφ)`, `ghost_right = p[1] * exp(+iφ)`.
    pub fn apply_complex_spatial(&self, field: &mut Array3<Complex64>) {
        let [nx, ny, nz] = field.shape();
        if self.config.periodic_x && nx >= 2 {
            let phi = self.config.bloch_phase[0];
            let (s, c) = phi.sin_cos();
            let pos = Complex64::new(c, s);
            let neg = Complex64::new(c, -s);
            for j in 0..ny {
                for k in 0..nz {
                    field[[0, j, k]] = field[[nx - 2, j, k]] * neg;
                    field[[nx - 1, j, k]] = field[[1, j, k]] * pos;
                }
            }
        }
        if self.config.periodic_y && ny >= 2 {
            let phi = self.config.bloch_phase[1];
            let (s, c) = phi.sin_cos();
            let pos = Complex64::new(c, s);
            let neg = Complex64::new(c, -s);
            for i in 0..nx {
                for k in 0..nz {
                    field[[i, 0, k]] = field[[i, ny - 2, k]] * neg;
                    field[[i, ny - 1, k]] = field[[i, 1, k]] * pos;
                }
            }
        }
        if self.config.periodic_z && nz >= 2 {
            let phi = self.config.bloch_phase[2];
            let (s, c) = phi.sin_cos();
            let pos = Complex64::new(c, s);
            let neg = Complex64::new(c, -s);
            for i in 0..nx {
                for j in 0..ny {
                    field[[i, j, 0]] = field[[i, j, nz - 2]] * neg;
                    field[[i, j, nz - 1]] = field[[i, j, 1]] * pos;
                }
            }
        }
    }

    #[must_use]
    pub fn is_bloch(&self) -> bool {
        self.config.bloch_phase.iter().any(|&p| p.abs() > 1e-12)
    }

    #[must_use]
    pub fn bloch_phase(&self) -> [f64; 3] {
        self.config.bloch_phase
    }
}

impl BoundaryCondition for PeriodicBoundaryCondition {
    fn name(&self) -> &str {
        if self.is_bloch() {
            "Bloch Periodic Boundary"
        } else {
            "Periodic Boundary"
        }
    }

    fn active_directions(&self) -> BoundaryDirections {
        self.active_directions
    }

    fn apply_scalar_spatial(
        &mut self,
        mut field: ArrayViewMut3<f64>,
        _grid: &dyn GridTopology,
        _time_step: usize,
        _dt: f64,
    ) -> KwaversResult<()> {
        self.wrap_x(field.reborrow())?;
        self.wrap_y(field.reborrow())?;
        self.wrap_z(field)?;
        Ok(())
    }

    fn apply_scalar_frequency(
        &mut self,
        _field: &mut Array3<kwavers_math::fft::Complex64>,
        _grid: &dyn GridTopology,
        _time_step: usize,
        _dt: f64,
    ) -> KwaversResult<()> {
        // Periodic boundaries in frequency domain are automatic (FFT assumes periodicity)
        Ok(())
    }

    fn supports_field_type(&self, field_type: BoundaryFieldType) -> bool {
        matches!(
            field_type,
            BoundaryFieldType::Pressure
                | BoundaryFieldType::Velocity
                | BoundaryFieldType::Displacement
                | BoundaryFieldType::Temperature
                | BoundaryFieldType::Electric
                | BoundaryFieldType::Magnetic
        )
    }

    fn reflection_coefficient(
        &self,
        _angle_degrees: f64,
        _frequency: f64,
        _sound_speed: f64,
    ) -> f64 {
        0.0
    }

    fn reset(&mut self) {}

    fn is_stateful(&self) -> bool {
        false
    }

    fn memory_usage(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

impl PeriodicBoundary for PeriodicBoundaryCondition {
    fn wrap_periodic(
        &mut self,
        field: ArrayViewMut3<f64>,
        _grid: &dyn GridTopology,
    ) -> KwaversResult<()> {
        self.apply_scalar_spatial(field, _grid, 0, 0.0)
    }

    fn phase_shift(&self) -> [f64; 3] {
        self.config.bloch_phase
    }
}
