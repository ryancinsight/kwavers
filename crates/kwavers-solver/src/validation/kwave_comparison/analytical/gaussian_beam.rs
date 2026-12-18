use leto::Array3;

use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_source::ParaxialGaussianBeam;

/// Analytical solution for Gaussian beam propagation (paraxial approximation).
///
/// # Mathematical Specification (Siegman 1986, *Lasers*, ch. 17)
///
/// ```text
/// p(r, z, t) = A₀(w₀/w(z)) exp(−r²/w(z)²) sin(k z − ωt + k r²/(2R(z)) − ψ(z))
/// w(z) = w₀√(1 + (z/z_R)²)    z_R = πw₀²/λ    1/R(z) = z/(z² + z_R²)
/// ψ(z) = arctan(z/z_R)         r = √(x² + y²)  z = z_abs − focal_z
/// ```
///
/// The beam and its phase are [`ParaxialGaussianBeam`], the expression
/// `kwavers_source::GaussianSource` uses, so the reference and the source
/// model agree (#1882). The axis is `x = y = 0`: on a [`Grid`] whose
/// coordinates start at the corner, [`Self::pressure_field`] puts it along a
/// grid edge, so shift the coordinates to centre it.
///
/// Validity: paraxial approximation requires w₀ > 3λ.
#[derive(Debug, Clone)]
pub struct GaussianBeam {
    pub amplitude: f64,
    pub frequency: f64,
    pub sound_speed: f64,
    pub waist_radius: f64,
    pub focal_z: f64,
}

impl GaussianBeam {
    /// Create new Gaussian beam. Validates f > 0, c₀ > 0, w₀ > 3λ.
    /// # Errors
    /// - Returns [`crate::KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    ///
    pub fn new(
        amplitude: f64,
        frequency: f64,
        sound_speed: f64,
        waist_radius: f64,
        focal_z: f64,
    ) -> KwaversResult<Self> {
        if frequency <= 0.0 {
            return Err(KwaversError::Validation(
                kwavers_core::error::validation::ValidationError::ConstraintViolation {
                    message: "Frequency must be positive".to_owned(),
                },
            ));
        }
        if sound_speed <= 0.0 {
            return Err(KwaversError::Validation(
                kwavers_core::error::validation::ValidationError::ConstraintViolation {
                    message: "Sound speed must be positive".to_owned(),
                },
            ));
        }
        if waist_radius <= 0.0 {
            return Err(KwaversError::Validation(
                kwavers_core::error::validation::ValidationError::ConstraintViolation {
                    message: "Waist radius must be positive".to_owned(),
                },
            ));
        }

        let wavelength = sound_speed / frequency;
        if waist_radius < 3.0 * wavelength {
            return Err(KwaversError::Validation(
                kwavers_core::error::validation::ValidationError::ConstraintViolation {
                    message: format!(
                        "Paraxial approximation requires w₀ > 3λ. Got w₀={:.3e}m, λ={:.3e}m",
                        waist_radius, wavelength
                    ),
                },
            ));
        }

        Ok(Self {
            amplitude,
            frequency,
            sound_speed,
            waist_radius,
            focal_z,
        })
    }

    /// The paraxial beam this reference evaluates.
    #[must_use]
    pub fn paraxial(&self) -> ParaxialGaussianBeam {
        ParaxialGaussianBeam::new(self.sound_speed / self.frequency, self.waist_radius)
    }

    /// Rayleigh range z_R = πw₀²/λ (m)
    #[must_use]
    pub fn rayleigh_range(&self) -> f64 {
        self.paraxial().rayleigh_range()
    }

    /// Beam width w(z) = w₀√(1 + (z/z_R)²) (m)
    #[must_use]
    pub fn beam_width(&self, z: f64) -> f64 {
        self.paraxial().width(z - self.focal_z)
    }

    /// Gouy phase ψ(z) = arctan(z/z_R) (rad), by which the beam's phase lags
    /// the plane wave `kz`.
    #[must_use]
    pub fn gouy_phase(&self, z: f64) -> f64 {
        self.paraxial().gouy_phase(z - self.focal_z)
    }

    /// Evaluate Gaussian beam pressure (real part) at given position and time.
    #[must_use]
    pub fn pressure(&self, x: f64, y: f64, z: f64, t: f64) -> f64 {
        let radial_sq = x.mul_add(x, y * y);
        let (envelope, phase) = self
            .paraxial()
            .amplitude_and_phase(radial_sq, z - self.focal_z);
        let omega = TWO_PI * self.frequency;
        self.amplitude * envelope * (-omega).mul_add(t, phase).sin()
    }

    /// Evaluate on 3D grid at time t.
    pub fn pressure_field(&self, grid: &Grid, t: f64) -> Array3<f64> {
        let mut field = Array3::zeros((grid.nx, grid.ny, grid.nz));
        for i in 0..grid.nx {
            for j in 0..grid.ny {
                for k in 0..grid.nz {
                    let (x, y, z) = grid.coords(i, j, k);
                    field[[i, j, k]] = self.pressure(x, y, z, t);
                }
            }
        }
        field
    }
}
