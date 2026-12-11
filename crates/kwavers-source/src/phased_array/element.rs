//! Array elements and per-element weighting.

use std::sync::Arc;

/// One element of a phased array.
///
/// Positions are absolute physical coordinates \[m\] in the same frame the
/// solver's [`kwavers_grid::Grid`] uses (cell centres at
/// `origin + index * spacing`); the array type snaps each element to its
/// nearest grid cell when lowering to a [`crate::GridSource`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArrayElement {
    /// Element centre position \[m\].
    pub position: [f64; 3],
    /// Radiation direction (unit vector). A velocity source lowered from
    /// this element injects along this direction: the signal is split into
    /// components `normal[c] * s(t)`. Planar arrays use the aperture
    /// normal; curved arrays point each element's normal at the centre of
    /// curvature (see [`super::PhasedArray::with_normals_toward`]).
    pub normal: [f64; 3],
    /// Apodisation amplitude weight (dimensionless, default 1). Multiplies
    /// the shared waveform amplitude. Set directly, or in bulk with
    /// [`super::PhasedArray::set_amplitudes`] /
    /// [`super::PhasedArray::apply_radial_apodisation`].
    pub amplitude: f64,
    /// Static per-element phase offset \[rad\], added to the phase law's
    /// value for this element. For calibration errors and fixed per-element
    /// corrections; the steering law itself belongs in the
    /// [`super::PhaseLaw`].
    pub phase_offset: f64,
}

impl ArrayElement {
    /// An element at `position` \[m\], radiating along `+z`, unit amplitude,
    /// no phase offset.
    #[must_use]
    pub fn new(position: [f64; 3]) -> Self {
        Self {
            position,
            normal: [0.0, 0.0, 1.0],
            amplitude: 1.0,
            phase_offset: 0.0,
        }
    }

    /// Set the radiation direction (stored as given; normalise first if
    /// the vector is not unit — lowering uses it verbatim as the component
    /// split, so a non-unit normal scales the injected velocity).
    #[must_use]
    pub fn with_normal(mut self, normal: [f64; 3]) -> Self {
        self.normal = normal;
        self
    }

    /// Set the apodisation amplitude weight.
    #[must_use]
    pub fn with_amplitude(mut self, amplitude: f64) -> Self {
        self.amplitude = amplitude;
        self
    }

    /// Set the static phase offset \[rad\].
    #[must_use]
    pub fn with_phase_offset(mut self, phase_offset: f64) -> Self {
        self.phase_offset = phase_offset;
        self
    }
}

/// Specification of one concentric ring for
/// [`super::PhasedArray::rings`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingSpec {
    /// Ring radius \[m\].
    pub radius: f64,
    /// Number of elements on the ring.
    pub count: usize,
    /// Azimuth of the first element \[rad\]; the rest follow at `2 * pi / count`.
    pub angle_offset: f64,
}

impl RingSpec {
    /// A ring of `count` elements at `radius` \[m\], first element at azimuth 0.
    #[must_use]
    pub fn new(radius: f64, count: usize) -> Self {
        Self {
            radius,
            count,
            angle_offset: 0.0,
        }
    }

    /// Set the azimuth \[rad\] of the first element.
    #[must_use]
    pub fn with_angle_offset(mut self, angle_offset: f64) -> Self {
        self.angle_offset = angle_offset;
        self
    }
}

/// Element directivity model: how an element's effective amplitude falls
/// off with the angle between its normal and the direction to the
/// array's radiation target (see
/// [`super::PhasedArray::with_directivity_target`]).
///
/// Directivity is an amplitude weight evaluated once per element when the
/// array is lowered (or when [`super::PhasedArray::effective_amplitude`]
/// is called), not a per-timestep cost.
#[derive(Clone, Default)]
pub enum Directivity {
    /// No angular falloff (point-source elements). The campaigns' model.
    #[default]
    Omnidirectional,
    /// Empirical `cos(theta)^n` falloff on the forward hemisphere.
    CosinePower(f64),
    /// Baffled circular piston. The dimensionless size parameter `ka` is
    /// wavenumber times element radius. Preserve the sign of the pressure
    /// sidelobes for coherent summation. The baffle blocks the rear hemisphere.
    Piston {
        /// Nonnegative, finite element size parameter at the drive frequency.
        ka: f64,
    },
    /// Arbitrary measured pattern as a function of the direction cosine.
    Custom(Arc<dyn Fn(f64) -> f64 + Send + Sync>),
}

impl Directivity {
    /// Weight for an element whose normal makes `cos_theta` with the
    /// direction to the radiation target.
    #[must_use]
    pub fn weight(&self, cos_theta: f64) -> f64 {
        match self {
            Self::Omnidirectional => 1.0,
            Self::CosinePower(n) => cos_theta.max(0.0).powf(*n),
            Self::Piston { ka } => {
                if !ka.is_finite() || *ka < 0.0 || !cos_theta.is_finite() {
                    return f64::NAN;
                }
                if cos_theta < 0.0 {
                    return 0.0;
                }
                let sine = (-cos_theta).mul_add(cos_theta, 1.0).max(0.0).sqrt();
                kwavers_math::jinc(ka * sine)
            }
            Self::Custom(f) => f(cos_theta),
        }
    }
}

impl std::fmt::Debug for Directivity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Omnidirectional => write!(f, "Omnidirectional"),
            Self::CosinePower(n) => write!(f, "CosinePower({n})"),
            Self::Piston { ka } => f.debug_struct("Piston").field("ka", ka).finish(),
            Self::Custom(_) => write!(f, "Custom(..)"),
        }
    }
}
