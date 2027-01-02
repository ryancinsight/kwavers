use aequitas::systems::si::quantities::{Dimensionless, Length};
use hyperion_photon_mc::photon::Photon;
use hyperion_photon_mc::scatter::{
    cross, get_perpendicular, normalize, sample_isotropic_direction,
};
use hyperion_photon_mc::UniformStream;
use kwavers_core::constants::numerical::TWO_PI;
use rand::Rng;

/// Adapts a `rand::Rng` to Hyperion's [`UniformStream`] trait.
pub(super) struct RngUniformStream<'a, R: Rng>(pub(super) &'a mut R);

impl<R: Rng> UniformStream for RngUniformStream<'_, R> {
    #[inline]
    fn next_unit(&mut self) -> f64 {
        self.0.gen::<f64>()
    }
}

/// Photon source specification
#[derive(Clone, Debug)]
pub enum PhotonSource {
    /// Pencil beam (collimated)
    PencilBeam {
        origin: [f64; 3],
        direction: [f64; 3],
    },

    /// Gaussian beam profile
    Gaussian {
        origin: [f64; 3],
        direction: [f64; 3],
        beam_waist: f64,
    },

    /// Isotropic point source
    Isotropic { origin: [f64; 3] },
}

impl PhotonSource {
    /// Create pencil beam source
    #[must_use]
    pub fn pencil_beam(origin: [f64; 3], direction: [f64; 3]) -> Self {
        Self::PencilBeam { origin, direction }
    }

    /// Create Gaussian beam source
    #[must_use]
    pub fn gaussian(origin: [f64; 3], direction: [f64; 3], beam_waist: f64) -> Self {
        Self::Gaussian {
            origin,
            direction,
            beam_waist,
        }
    }

    /// Create isotropic point source
    #[must_use]
    pub fn isotropic(origin: [f64; 3]) -> Self {
        Self::Isotropic { origin }
    }

    /// Launch a photon based on current source type
    pub(crate) fn launch_photon<R: Rng>(&self, rng: &mut R) -> Photon {
        match self {
            Self::PencilBeam { origin, direction } => Photon {
                position: origin.map(Length::from_base),
                direction: normalize(direction.map(Dimensionless::from_base)),
                weight: Dimensionless::from_base(1.),
            },

            Self::Gaussian {
                origin,
                direction,
                beam_waist,
            } => {
                // Sample from 2D Gaussian profile
                let r = beam_waist * (-2.0 * rng.gen::<f64>().ln()).sqrt();
                let theta = TWO_PI * rng.gen::<f64>();

                // Perpendicular directions to beam
                let dir_norm = normalize(direction.map(Dimensionless::from_base));
                let perp1 = get_perpendicular(dir_norm);
                let perp2 = cross(dir_norm, perp1).map(Dimensionless::into_base);
                let perp1 = perp1.map(Dimensionless::into_base);

                let offset = [
                    (r * theta.cos()).mul_add(perp1[0], r * theta.sin() * perp2[0]),
                    (r * theta.cos()).mul_add(perp1[1], r * theta.sin() * perp2[1]),
                    (r * theta.cos()).mul_add(perp1[2], r * theta.sin() * perp2[2]),
                ];

                Photon {
                    position: [
                        origin[0] + offset[0],
                        origin[1] + offset[1],
                        origin[2] + offset[2],
                    ]
                    .map(Length::from_base),
                    direction: dir_norm,
                    weight: Dimensionless::from_base(1.),
                }
            }

            Self::Isotropic { origin } => {
                // Sample uniformly on unit sphere
                Photon {
                    position: origin.map(Length::from_base),
                    direction: sample_isotropic_direction(&mut RngUniformStream(rng)),
                    weight: Dimensionless::from_base(1.),
                }
            }
        }
    }
}
