//! Host medium preparation for GPU PSTD execution.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
#[cfg(test)]
use kwavers_medium::absorption::power_law::reference_loss_from_decibels_per_centimetre;
use kwavers_medium::{core::MIN_PHYSICAL_SOUND_SPEED, Medium};
use kwavers_solver::forward::pstd::config::PowerLawDispersion;

/// Distance from a degenerate exponent (`y = 0`, or `y = 1` for the causal
/// form) below which an exponent counts as that value: far above the rounding
/// of a value near 1 and far below any physically distinct tissue exponent.
const POWER_LAW_SENTINEL_TOLERANCE: f64 = 1e-12;

/// Prepared power-law prefactors in SI Np/m at the 1 MHz reference, either
/// one uniform value (typed host input)
/// or one per voxel (medium's typed prefactor, pushed already converted).
#[derive(Clone, Debug)]
pub(super) enum PreparedAbsorptionCoefficients {
    Uniform(f64),
    Spatial(Vec<f64>),
}

impl PreparedAbsorptionCoefficients {
    pub(super) fn at(&self, index: usize) -> f64 {
        match self {
            Self::Uniform(coefficient) => *coefficient,
            Self::Spatial(coefficients) => coefficients[index],
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Uniform(_) => 0,
            Self::Spatial(coefficients) => coefficients
                .capacity()
                .saturating_mul(std::mem::size_of::<f64>()),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct PreparedAbsorption {
    pub(super) exponent: f64,
    pub(super) dispersion: PowerLawDispersion,
    pub(super) coefficients: PreparedAbsorptionCoefficients,
}

struct PowerLawResolver {
    dispersion: PowerLawDispersion,
    fallback_exponent: f64,
    exponent: Option<f64>,
    coefficients: Option<Vec<f64>>,
    uniform_coefficient: Option<f64>,
}

impl PowerLawResolver {
    fn new(
        reference_loss: aequitas::systems::si::quantities::ReciprocalLength,
        alpha_power: f64,
        dispersion: PowerLawDispersion,
        total: usize,
    ) -> KwaversResult<Self> {
        validate_absorption_coefficient(reference_loss.into_base(), "reference_loss")?;
        if reference_loss.into_base() > 0.0 {
            validate_active_power_law_exponent(alpha_power, dispersion)?;
            // Both explicit and medium coefficients are SI
            // Np/m at 1 MHz, matching what the medium path pushes.
            return Ok(Self {
                dispersion,
                fallback_exponent: alpha_power,
                exponent: Some(alpha_power),
                coefficients: None,
                uniform_coefficient: Some(reference_loss.into_base()),
            });
        }
        Ok(Self {
            dispersion,
            fallback_exponent: alpha_power,
            exponent: None,
            coefficients: Some(Vec::with_capacity(total)),
            uniform_coefficient: None,
        })
    }

    fn uses_medium(&self) -> bool {
        self.coefficients.is_some()
    }

    fn push_medium_pair(
        &mut self,
        index: usize,
        coefficient: f64,
        medium_power: f64,
    ) -> KwaversResult<()> {
        let coefficients = self
            .coefficients
            .as_mut()
            .expect("invariant: medium pairs are pushed only for delegated absorption");
        validate_absorption_coefficient(
            coefficient,
            format_args!("medium alpha coefficient at flat index {index}"),
        )?;
        coefficients.push(coefficient);
        if coefficient == 0.0 {
            return Ok(());
        }
        // Only the existing zero/unset sentinel delegates to configuration.
        // An active y=1 is not an unset value; causal validation rejects it.
        let effective_power = if medium_power.abs() <= POWER_LAW_SENTINEL_TOLERANCE {
            self.fallback_exponent
        } else {
            medium_power
        };
        validate_active_power_law_exponent(effective_power, self.dispersion)?;
        if self
            .exponent
            .is_some_and(|resolved| resolved != effective_power)
        {
            return Err(KwaversError::FeatureNotAvailable(format!(
                "Hephaestus PSTD requires one active absorption exponent; medium flat index {index} uses {effective_power}"
            )));
        }
        self.exponent = Some(effective_power);
        Ok(())
    }

    fn finish(self) -> Option<PreparedAbsorption> {
        self.exponent.map(|exponent| PreparedAbsorption {
            exponent,
            dispersion: self.dispersion,
            coefficients: self.uniform_coefficient.map_or_else(
                || {
                    PreparedAbsorptionCoefficients::Spatial(
                        self.coefficients
                            .expect("invariant: delegated absorption retains coefficients"),
                    )
                },
                PreparedAbsorptionCoefficients::Uniform,
            ),
        })
    }
}

/// Provider-ready host snapshot of the medium fields consumed by GPU PSTD.
///
/// Construction traverses the medium once, converts uploaded fields to the
/// GPU's native `f32` representation, and resolves the power-law coefficient /
/// exponent ownership contract before CPML preparation or device acquisition.
/// The snapshot can therefore be retained by batch-oriented solver adapters
/// without retaining a borrowed [`Medium`].
#[derive(Clone, Debug)]
pub struct PstdMediumSnapshot {
    pub(super) c0_flat: Vec<f32>,
    pub(super) rho0_flat: Vec<f32>,
    pub(super) bon_a_flat: Vec<f32>,
    pub(super) c_ref: f64,
    pub(super) absorption: Option<PreparedAbsorption>,
    reference_loss: aequitas::systems::si::quantities::ReciprocalLength,
    alpha_power: f64,
    power_law_dispersion: PowerLawDispersion,
}

impl PstdMediumSnapshot {
    /// Capture and validate the medium fields required by GPU PSTD.
    ///
    /// A positive `reference_loss` and `alpha_power` form one uniform
    /// absorption pair that overrides the medium. Zero coefficient delegates
    /// both values to the medium; all active voxels must then resolve to one
    /// exponent because the GPU solver owns one fractional-Laplacian symbol.
    /// `power_law_dispersion` selects the causal form, which excludes `y = 1`,
    /// or absorption without dispersion, which admits it.
    ///
    /// # Errors
    ///
    /// Returns an error when the grid exceeds GPU addressing limits, an
    /// absorption coefficient is invalid, an enabled exponent is singular, or
    /// active medium voxels use heterogeneous exponents.
    pub fn from_medium<M: Medium + ?Sized>(
        grid: &Grid,
        medium: &M,
        reference_loss: aequitas::systems::si::quantities::ReciprocalLength,
        alpha_power: f64,
        power_law_dispersion: PowerLawDispersion,
    ) -> KwaversResult<Self> {
        let total = super::validate_pstd_grid_shape(grid).map_err(KwaversError::InvalidInput)?;
        let mut c0_flat = Vec::with_capacity(total);
        let mut rho0_flat = Vec::with_capacity(total);
        let mut bon_a_flat = Vec::with_capacity(total);
        let mut absorption =
            PowerLawResolver::new(reference_loss, alpha_power, power_law_dispersion, total)?;
        let mut c_ref = MIN_PHYSICAL_SOUND_SPEED;

        for ix in 0..grid.nx {
            for iy in 0..grid.ny {
                for iz in 0..grid.nz {
                    let flat = c0_flat.len();
                    let sound_speed = medium.sound_speed(ix, iy, iz).into_base();
                    c_ref = c_ref.max(sound_speed);
                    c0_flat.push(sound_speed as f32);
                    rho0_flat.push(medium.density(ix, iy, iz).into_base() as f32);
                    bon_a_flat.push((medium.nonlinearity(ix, iy, iz).into_base() / 2.0) as f32);
                    if absorption.uses_medium() {
                        let (x, y, z) = grid.indices_to_coordinates(ix, iy, iz);
                        absorption.push_medium_pair(
                            flat,
                            medium.alpha_coefficient(x, y, z, grid).into_base(),
                            medium.alpha_power(x, y, z, grid),
                        )?;
                    }
                }
            }
        }

        Ok(Self {
            c0_flat,
            rho0_flat,
            bon_a_flat,
            c_ref,
            absorption: absorption.finish(),
            reference_loss,
            alpha_power,
            power_law_dispersion,
        })
    }

    /// Return the heap bytes retained by the packed medium fields.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.c0_flat
            .capacity()
            .saturating_add(self.rho0_flat.capacity())
            .saturating_add(self.bon_a_flat.capacity())
            .saturating_mul(std::mem::size_of::<f32>())
            .saturating_add(
                self.absorption
                    .as_ref()
                    .map_or(0, |absorption| absorption.coefficients.resident_bytes()),
            )
    }

    pub(super) fn validate_absorption_config(
        &self,
        reference_loss: aequitas::systems::si::quantities::ReciprocalLength,
        alpha_power: f64,
        power_law_dispersion: PowerLawDispersion,
    ) -> KwaversResult<()> {
        if self.reference_loss != reference_loss
            || self.alpha_power != alpha_power
            || self.power_law_dispersion != power_law_dispersion
        {
            return Err(KwaversError::InvalidInput(format!(
                "GPU PSTD medium snapshot was prepared for absorption ({:?}, {}, {:?}) but the run requested ({reference_loss:?}, {alpha_power}, {power_law_dispersion:?})",
                self.reference_loss, self.alpha_power, self.power_law_dispersion
            )));
        }
        Ok(())
    }
}

/// Rejects a power-law coefficient that is not a finite, non-negative
/// coefficient in the caller’s units; `what` names it in the error.
pub(super) fn validate_absorption_coefficient(
    coefficient: f64,
    what: impl std::fmt::Display,
) -> KwaversResult<()> {
    if !coefficient.is_finite() || coefficient < 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "GPU PSTD {what} must be finite and non-negative; got {coefficient}"
        )));
    }
    Ok(())
}

pub(super) fn validate_active_power_law_exponent(
    alpha_power: f64,
    dispersion: PowerLawDispersion,
) -> KwaversResult<()> {
    if !alpha_power.is_finite() {
        return Err(KwaversError::InvalidInput(format!(
            "GPU PSTD alpha_power must be finite for enabled absorption; got {alpha_power}"
        )));
    }
    if dispersion == PowerLawDispersion::Causal
        && (alpha_power - 1.0).abs() < POWER_LAW_SENTINEL_TOLERANCE
    {
        return Err(KwaversError::InvalidInput(format!(
            "GPU PSTD alpha_power must not equal 1.0 with causal dispersion, where tan(pi*y/2) is singular; set PowerLawDispersion::Omitted to absorb without dispersion; got {alpha_power}"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct PowerLawAbsorption {
    exponent: f64,
    explicit_coefficient: Option<f64>,
}

#[cfg(test)]
fn resolve_power_law_absorption(
    alpha_coeff_db: f64,
    alpha_power: f64,
    dispersion: PowerLawDispersion,
    medium_pairs: impl IntoIterator<Item = (f64, f64)>,
) -> KwaversResult<Option<PowerLawAbsorption>> {
    let pairs = medium_pairs.into_iter();
    let mut resolver = PowerLawResolver::new(
        reference_loss_from_decibels_per_centimetre(alpha_coeff_db),
        alpha_power,
        dispersion,
        pairs.size_hint().0,
    )?;
    if resolver.uses_medium() {
        for (index, (coefficient, medium_power)) in pairs.enumerate() {
            resolver.push_medium_pair(index, coefficient, medium_power)?;
        }
    }
    Ok(resolver.finish().map(|absorption| PowerLawAbsorption {
        exponent: absorption.exponent,
        explicit_coefficient: match absorption.coefficients {
            PreparedAbsorptionCoefficients::Uniform(coefficient) => Some(coefficient),
            PreparedAbsorptionCoefficients::Spatial(_) => None,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::{resolve_power_law_absorption, PowerLawAbsorption};
    // The caller's k-Wave dB prefactor is converted once to the SI base
    // prefactor at the resolver boundary.
    use kwavers_core::constants::DB_TO_NP;
    use kwavers_solver::forward::pstd::config::PowerLawDispersion::{Causal, Omitted};

    #[test]
    fn zero_explicit_and_medium_absorption_is_lossless() {
        assert_eq!(
            resolve_power_law_absorption(0.0, 1.0, Causal, [(0.0, 1.0)])
                .expect("inactive medium coefficients do not enable absorption"),
            None
        );
    }

    #[test]
    fn explicit_absorption_pair_overrides_medium_pair() {
        assert_eq!(
            resolve_power_law_absorption(0.75, 1.5, Causal, [(0.4, 1.2)])
                .expect("valid explicit absorption pair"),
            Some(PowerLawAbsorption {
                exponent: 1.5,
                explicit_coefficient: Some(0.75 * DB_TO_NP * 100.0),
            })
        );
    }

    #[test]
    fn medium_absorption_resolves_one_uniform_active_exponent() {
        assert_eq!(
            resolve_power_law_absorption(0.0, 1.5, Causal, [(0.2, 1.3), (0.0, 1.7), (0.4, 1.3)])
                .expect("uniform active medium exponent"),
            Some(PowerLawAbsorption {
                exponent: 1.3,
                explicit_coefficient: None,
            })
        );
    }

    #[test]
    fn active_medium_unit_exponent_is_not_a_configuration_sentinel() {
        let error = resolve_power_law_absorption(0.0, 1.5, Causal, [(0.2, 1.0)])
            .expect_err("causal medium y=1 must reject regardless of configured exponent");
        assert_eq!(
            error.to_string(),
            "Invalid input: GPU PSTD alpha_power must not equal 1.0 with causal dispersion, where tan(pi*y/2) is singular; set PowerLawDispersion::Omitted to absorb without dispersion; got 1"
        );
    }

    /// The configured exponent is validated only where a voxel falls back to
    /// it: an unused configured `y = 1` is accepted when every absorbing
    /// voxel uses the medium's exponent (KW-PSTD-UNIT-EXPONENT-BACKENDS).
    #[test]
    fn unused_configured_unit_exponent_is_accepted() {
        assert_eq!(
            resolve_power_law_absorption(0.0, 1.0, Causal, [(0.2, 1.5), (0.4, 1.5)])
                .expect("unused configured y = 1 is accepted"),
            Some(PowerLawAbsorption {
                exponent: 1.5,
                explicit_coefficient: None,
            })
        );
    }

    /// ...while a voxel that falls back to the configured exponent validates
    /// it: an absorbing sentinel voxel with a configured `y = 1` rejects
    /// under causal dispersion.
    #[test]
    fn fallback_to_a_configured_unit_exponent_rejects() {
        let error = resolve_power_law_absorption(0.0, 1.0, Causal, [(0.2, 0.0), (0.4, 1.5)])
            .expect_err("fallback y = 1 rejects under causal dispersion");
        assert_eq!(
            error.to_string(),
            "Invalid input: GPU PSTD alpha_power must not equal 1.0 with causal dispersion, where tan(pi*y/2) is singular; set PowerLawDispersion::Omitted to absorb without dispersion; got 1"
        );
    }

    #[test]
    fn heterogeneous_medium_absorption_exponents_are_rejected() {
        let error = resolve_power_law_absorption(0.0, 1.5, Causal, [(0.2, 1.3), (0.4, 1.7)])
            .expect_err("one GPU spectral symbol cannot represent multiple exponents");
        assert_eq!(
            error.to_string(),
            "Feature not available: Hephaestus PSTD requires one active absorption exponent; medium flat index 1 uses 1.7"
        );
    }

    #[test]
    fn enabled_absorption_rejects_singular_power_law_exponent() {
        let error = resolve_power_law_absorption(0.0022, 1.0, Causal, [])
            .expect_err("enabled causal absorption cannot use y=1");
        assert_eq!(
            error.to_string(),
            "Invalid input: GPU PSTD alpha_power must not equal 1.0 with causal dispersion, where tan(pi*y/2) is singular; set PowerLawDispersion::Omitted to absorb without dispersion; got 1"
        );
    }

    /// Without dispersion `y = 1` is an ordinary exponent: an explicit pair
    /// keeps it, and a medium-supplied `y = 1` is the medium's exponent rather
    /// than a sentinel for the configured fallback.
    #[test]
    fn omitted_dispersion_admits_a_unit_exponent() {
        assert_eq!(
            resolve_power_law_absorption(0.0022, 1.0, Omitted, [])
                .expect("y = 1 without dispersion"),
            Some(PowerLawAbsorption {
                exponent: 1.0,
                explicit_coefficient: Some(0.0022 * DB_TO_NP * 100.0),
            })
        );
        assert_eq!(
            resolve_power_law_absorption(0.0, 1.5, Omitted, [(0.2, 1.0), (0.4, 1.0)])
                .expect("medium y = 1 without dispersion"),
            Some(PowerLawAbsorption {
                exponent: 1.0,
                explicit_coefficient: None,
            })
        );
        // y = 0 stays the medium's "unset" sentinel either way.
        assert_eq!(
            resolve_power_law_absorption(0.0, 1.5, Omitted, [(0.2, 0.0)])
                .expect("sentinel exponent delegates to configuration"),
            Some(PowerLawAbsorption {
                exponent: 1.5,
                explicit_coefficient: None,
            })
        );
    }
}
