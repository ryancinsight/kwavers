//! Core structure definition for heterogeneous medium
//!
//! Following GRASP principle: Separated core data structure from trait implementations
//! to achieve optimal cohesion per senior engineering standards.

use super::AbsorptionField;
use crate::homogeneous::HomogeneousMedium;
use crate::{
    acoustic::AcousticProperties,
    bubble::{BubbleProperties, BubbleState},
    core::{ArrayAccess, CoreMedium},
    elastic::ElasticArrayAccess,
    optical::MediumOpticalProperties,
    thermal::{ThermalField, ThermalProperties},
    viscous::ViscousProperties,
};
use aequitas::systems::si::units::PerMeter;
use aequitas::systems::si::{dimensions, quantities::Frequency};
use kwavers_core::constants::REFERENCE_FREQUENCY_HZ;
use kwavers_grid::Grid;
use leto::Array3;

/// Medium with spatially varying properties
///
/// **Design Principle**: Single Responsibility - Pure data container
/// Following TSE 2025 "Separation of Concerns in Scientific Computing"
///
/// Note: The Clone derive is kept but should be used sparingly due to the
/// large memory footprint of this struct. Consider using Arc for sharing.
#[derive(Debug, Clone)]
pub struct HeterogeneousMedium {
    /// Whether to use trilinear interpolation for point queries
    pub use_trilinear_interpolation: bool,

    // Core acoustic properties
    pub density: Array3<f64>,
    pub sound_speed: Array3<f64>,
    pub viscosity: Array3<f64>,
    pub surface_tension: Array3<f64>,
    pub ambient_pressure: f64,
    pub vapor_pressure: Array3<f64>,
    pub polytropic_index: Array3<f64>,

    // Thermal properties
    pub specific_heat: Array3<f64>,
    pub thermal_conductivity: Array3<f64>,
    pub thermal_expansion: Array3<f64>,
    pub gas_diffusion_coeff: Array3<f64>,
    pub thermal_diffusivity: Array3<f64>,
    pub temperature: Array3<f64>,

    // Optical properties
    pub mu_a: Array3<f64>,
    pub mu_s_prime: Array3<f64>,

    // Bubble dynamics
    pub bubble_radius: Array3<f64>,
    pub bubble_velocity: Array3<f64>,

    // Acoustic parameters
    pub delta: Array3<f64>,
    pub b_a: Array3<f64>,
    /// Reference attenuation in Np/m, evaluated at the medium reference frequency.
    /// This is the TOTAL attenuation (absorption + scattering) and is what
    /// propagation uses.
    pub absorption: AbsorptionField<dimensions::ReciprocalLength>,
    /// Dimensionless power-law exponent y per voxel.
    pub alpha_power: AbsorptionField<dimensions::Dimensionless>,
    /// Absorbed share of total attenuation per voxel, dimensionless in
    /// [0, 1] (kwavers #1726). Heat-source and absorbed-power paths use
    /// α_abs = fraction · α_total; propagation keeps total α. Skull: 0.28
    /// (Pinton et al. 2012 via Kosciessa et al. 2026); soft tissue: 1.00,
    /// stated explicitly. Bracket variants replace both endpoints.
    pub(crate) absorption_fraction: AbsorptionField<dimensions::Dimensionless>,
    pub nonlinearity: Array3<f64>,

    // Viscoelastic properties
    pub shear_sound_speed: Array3<f64>,
    pub shear_viscosity_coeff: Array3<f64>,
    pub bulk_viscosity_coeff: Array3<f64>,

    // Elastic properties
    pub lame_lambda: Array3<f64>,
    pub lame_mu: Array3<f64>,

    // Frequency reference
    pub reference_frequency: Frequency,
}

impl HeterogeneousMedium {
    /// Create new heterogeneous medium with default initialization
    ///
    /// **Evidence-Based Design**: Following Hamilton & Blackstock (1998)
    /// acoustic parameter initialization standards.
    #[must_use]
    pub fn new(nx: usize, ny: usize, nz: usize, use_trilinear_interpolation: bool) -> Self {
        Self {
            use_trilinear_interpolation,
            density: Array3::zeros([nx, ny, nz]),
            sound_speed: Array3::zeros([nx, ny, nz]),
            viscosity: Array3::zeros([nx, ny, nz]),
            surface_tension: Array3::zeros([nx, ny, nz]),
            ambient_pressure: 0.0,
            vapor_pressure: Array3::zeros([nx, ny, nz]),
            polytropic_index: Array3::zeros([nx, ny, nz]),
            specific_heat: Array3::zeros([nx, ny, nz]),
            thermal_conductivity: Array3::zeros([nx, ny, nz]),
            thermal_expansion: Array3::zeros([nx, ny, nz]),
            gas_diffusion_coeff: Array3::zeros([nx, ny, nz]),
            thermal_diffusivity: Array3::zeros([nx, ny, nz]),
            mu_a: Array3::zeros([nx, ny, nz]),
            mu_s_prime: Array3::zeros([nx, ny, nz]),
            temperature: Array3::zeros([nx, ny, nz]),
            bubble_radius: Array3::zeros([nx, ny, nz]),
            bubble_velocity: Array3::zeros([nx, ny, nz]),

            delta: Array3::zeros([nx, ny, nz]),
            b_a: Array3::zeros([nx, ny, nz]),
            absorption: AbsorptionField::from_base(Array3::zeros([nx, ny, nz])),
            alpha_power: AbsorptionField::from_base(Array3::from_elem([nx, ny, nz], 1.0)),
            absorption_fraction: AbsorptionField::from_base(Array3::from_elem([nx, ny, nz], 1.0)),
            nonlinearity: Array3::zeros([nx, ny, nz]),
            shear_sound_speed: Array3::zeros([nx, ny, nz]),
            shear_viscosity_coeff: Array3::zeros([nx, ny, nz]),
            bulk_viscosity_coeff: Array3::zeros([nx, ny, nz]),
            lame_lambda: Array3::zeros([nx, ny, nz]),
            lame_mu: Array3::zeros([nx, ny, nz]),
            reference_frequency: Frequency::from_base(REFERENCE_FREQUENCY_HZ),
        }
    }

    /// Create an acoustic-only medium without allocating non-acoustic arrays.
    ///
    /// Equivalent to `new` but documents intent: the caller will populate only
    /// acoustic fields (`sound_speed`, `density`, `absorption`, `alpha_power`,
    /// `nonlinearity`) and the non-acoustic arrays remain zero-initialised.
    /// Saves no memory relative to `new` because the struct layout is fixed;
    /// use this to signal acoustic-only intent at the call site.
    #[inline]
    #[must_use]
    pub fn new_acoustic_only(
        nx: usize,
        ny: usize,
        nz: usize,
        use_trilinear_interpolation: bool,
    ) -> Self {
        Self::new(nx, ny, nz, use_trilinear_interpolation)
    }

    /// Absorption fraction (absorbed share of total attenuation, dimensionless
    /// in [0, 1]) at a grid index (kwavers #1726).
    #[must_use]
    pub fn absorption_fraction_at(&self, index: [usize; 3]) -> f64 {
        self.absorption_fraction.get(index).into_base()
    }

    /// Set one voxel's absorbed share of total attenuation.
    ///
    /// # Errors
    /// The fraction is non-finite or outside `[0, 1]`.
    pub fn set_absorption_fraction_at(
        &mut self,
        index: [usize; 3],
        fraction: f64,
    ) -> kwavers_core::error::KwaversResult<()> {
        use aequitas::systems::si::quantities::Dimensionless;
        use kwavers_core::error::{KwaversError, ValidationError};
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            return Err(KwaversError::Validation(ValidationError::InvalidValue {
                parameter: "absorption_fraction".to_owned(),
                value: fraction,
                reason: "Absorption fraction must be finite and within [0, 1]".to_owned(),
            }));
        }
        self.absorption_fraction
            .set(index, Dimensionless::from_base(fraction));
        Ok(())
    }

    /// Absorbed attenuation α_abs = fraction · α_total at a grid index, in
    /// Np/m at the medium reference frequency (kwavers #1726). This is the
    /// coefficient heat-source and absorbed-power paths must use;
    /// propagation uses the total `absorption` field.
    #[must_use]
    pub fn absorbed_absorption_at(&self, index: [usize; 3]) -> f64 {
        self.absorption_fraction_at(index) * self.absorption.get(index).into_base()
    }

    /// Sample a spatially-varying field at continuous coordinates `(x, y, z)`.
    ///
    /// Dispatches to trilinear interpolation or nearest-neighbour lookup based
    /// on `self.use_trilinear_interpolation`. All property trait impls funnel
    /// through this single call, keeping the dispatch flag at one site.
    #[inline]
    pub(crate) fn lookup_field(
        &self,
        field: &leto::Array3<f64>,
        x: f64,
        y: f64,
        z: f64,
        grid: &Grid,
    ) -> f64 {
        crate::heterogeneous::interpolation::HetTrilinearInterpolator::get_field_value(
            field,
            x,
            y,
            z,
            grid,
            self.use_trilinear_interpolation,
        )
    }

    /// Construct a heterogeneous medium by expanding a homogeneous medium
    /// across the provided grid. Scalar properties are broadcast; cached
    /// arrays are copied directly when available.
    /// # Errors
    ///
    /// Returns a Hyperion transport error when the homogeneous medium contains
    /// an invalid reduced-scattering coefficient.
    pub fn from_homogeneous(
        h: &HomogeneousMedium,
        grid: &Grid,
    ) -> Result<Self, hyperion::TransportError<f64>> {
        let (nx, ny, nz) = grid.dimensions();
        let fill = |val: f64| Array3::from_elem([nx, ny, nz], val);

        // Arrays via trait-provided views
        let density = h.density_array().to_contiguous();
        let sound_speed = h.sound_speed_array().to_contiguous();
        let absorption = h.absorption_array().to_contiguous();
        let nonlinearity = h.nonlinearity_array().to_contiguous();

        // Elastic arrays
        let lame_lambda_arr = h.lame_lambda_array();
        let lame_mu_arr = h.lame_mu_array();

        // Scalar properties via trait methods
        let ref_freq = h.reference_frequency();
        let vis = h.viscosity(0.0, 0.0, 0.0, grid).into_base();
        let shear_vis = h.shear_viscosity(0.0, 0.0, 0.0, grid).into_base();
        let bulk_vis = h.bulk_viscosity(0.0, 0.0, 0.0, grid).into_base();
        let surf_tension = h.surface_tension(0.0, 0.0, 0.0, grid).into_base();
        let amb_pressure = h.ambient_pressure(0.0, 0.0, 0.0, grid).into_base();
        let vap_pressure = h.vapor_pressure(0.0, 0.0, 0.0, grid).into_base();
        let polytropic = h.polytropic_index(0.0, 0.0, 0.0, grid).into_base();

        let c_p = h.specific_heat(0.0, 0.0, 0.0, grid).into_base();
        let k_t = h.thermal_conductivity(0.0, 0.0, 0.0, grid).into_base();
        let alpha_t = h.thermal_expansion(0.0, 0.0, 0.0, grid).into_base();
        let gas_diff = h.gas_diffusion_coefficient(0.0, 0.0, 0.0, grid).into_base();
        let mu_a = h
            .optical_absorption_coefficient(0.0, 0.0, 0.0, grid)
            .into_base();
        let mu_sp = h
            .optical_reduced_scattering_coefficient(0.0, 0.0, 0.0, grid)?
            .in_unit::<PerMeter>();

        // Thermal diffusivity approximation: k / (rho * c)
        // Compute per-voxel using arrays
        let mut thermal_diffusivity = Array3::zeros([nx, ny, nz]);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let rho = density[[i, j, k]].max(1e-12);
                    thermal_diffusivity[[i, j, k]] = k_t / (rho * c_p);
                }
            }
        }

        // Shear sound speed per voxel: sqrt(mu / rho)
        let mut shear_speed_arr = Array3::zeros([nx, ny, nz]);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let mu = lame_mu_arr[[i, j, k]].max(0.0);
                    let rho = density[[i, j, k]].max(1e-12);
                    shear_speed_arr[[i, j, k]] = (mu / rho).sqrt();
                }
            }
        }

        Ok(Self {
            use_trilinear_interpolation: true,
            density,
            sound_speed,
            viscosity: fill(vis),
            surface_tension: fill(surf_tension),
            ambient_pressure: amb_pressure,
            vapor_pressure: fill(vap_pressure),
            polytropic_index: fill(polytropic),

            specific_heat: fill(c_p),
            thermal_conductivity: fill(k_t),
            thermal_expansion: fill(alpha_t),
            gas_diffusion_coeff: fill(gas_diff),
            thermal_diffusivity,
            temperature: h.thermal_field().clone(),

            mu_a: fill(mu_a),
            mu_s_prime: fill(mu_sp),

            bubble_radius: h.bubble_radius().clone(),
            bubble_velocity: h.bubble_velocity().clone(),

            delta: fill(0.0), // power law exponent not exposed directly; keep 0
            b_a: nonlinearity.clone(),
            absorption: AbsorptionField::from_base(absorption),
            // Propagate alpha_power from homogeneous medium (uniform broadcast).
            alpha_power: AbsorptionField::from_base(fill(h.alpha_power(0.0, 0.0, 0.0, grid))),
            // Broadcast the homogeneous absorption fraction (kwavers #1726).
            absorption_fraction: AbsorptionField::from_base(fill(h.absorption_fraction())),
            nonlinearity,

            shear_sound_speed: shear_speed_arr,
            shear_viscosity_coeff: fill(shear_vis),
            bulk_viscosity_coeff: fill(bulk_vis),

            lame_lambda: lame_lambda_arr,
            lame_mu: lame_mu_arr,

            reference_frequency: ref_freq,
        })
    }
}
