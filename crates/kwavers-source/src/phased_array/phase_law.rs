//! Composable phase law for phased-array elements.
//!
//! Every array campaign in the programme (SSS array validation, SPP audit,
//! steered-vortex audit) drove its elements with the same law, assembled by
//! hand each time:
//!
//! ```text
//! phi_e = k * R_e + m * theta_e
//! ```
//!
//! with `R_e = |target - r_e|` the element-to-target distance, `k` the
//! wavenumber, `theta_e` the element azimuth about the array centre, and
//! `m` the vortex topological charge. [`PhaseLaw`] makes that law a value:
//! a sum of separable [`PhaseTerm`]s, built fluently, evaluated per element.
//!
//! # Sign convention (load-bearing)
//!
//! The drive signal of element `e` is `sin(omega * t + phi_e)`. A source
//! radiating `sin(omega * t + phi)` contributes retarded phase
//! `phi - k * R` at distance `R`, so the focusing term `+k * R_e` makes
//! every element arrive in phase at the target. The opposite sign
//! anti-focuses: the array-validation campaign's first revision used
//! `k * (F - r)` and produced a defocused field that the solver reproduced
//! faithfully — the convention is stated here, once, and pinned by tests,
//! instead of being re-derived (and once re-mistaken) per harness.

use std::f64::consts::TAU;

/// One additive term of a [`PhaseLaw`].
///
/// Terms are evaluated at an element position and summed. The variants are
/// a closed set (static dispatch: evaluation is a `match`, never a vtable),
/// so a law's cost per element is proportional to its term count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PhaseTerm {
    /// Path-length compensation toward `target`: `+k * (|target - r| - reference)`.
    ///
    /// `reference` is an optional distance subtracted before scaling, so the
    /// law can be expressed relative to a nominal focal distance
    /// (`k * (R - F)`, the form the array-validation campaign used) instead
    /// of absolute (`k * R`, the steered-vortex audit's form). The two
    /// differ by a global phase `k * F` common to all elements.
    Focusing {
        /// Target point the array focuses or steers to \[m\].
        target: [f64; 3],
        /// Wavenumber `k = 2 * pi * f / c` [rad/m].
        wavenumber: f64,
        /// Optional reference distance subtracted from `R` \[m\].
        reference: Option<f64>,
    },
    /// Helical (vortex) term: `+m * theta`, with `theta` the azimuth of the
    /// element about `centre`, measured in the plane perpendicular to
    /// `axis` from the `reference` direction toward `axis x reference`.
    ///
    /// With `axis = +z` and `reference = +x`, `theta = atan2(y, x)` — the
    /// steered-vortex audit's convention. An element exactly at `centre`
    /// (azimuth undefined) contributes 0, matching the audit's guard.
    Helical {
        /// Topological charge `m` (signed; the sign sets the handedness).
        charge: i32,
        /// Centre the azimuth is measured about \[m\].
        centre: [f64; 3],
        /// Vortex axis (need not be unit; normalised internally).
        axis: [f64; 3],
        /// In-plane reference direction `theta = 0` (projected perpendicular
        /// to `axis` internally).
        reference: [f64; 3],
    },
    /// Linear phase gradient: `+g . r` \[rad\], with `g` in rad/m.
    ///
    /// The classical beam-steering term: a phase ramp across the aperture
    /// tilts the radiated wavefront. Provided for laws expressed as a
    /// gradient rather than a target point; the two are equivalent to first
    /// order in the steering angle.
    Linear {
        /// Phase gradient [rad/m].
        gradient: [f64; 3],
    },
    /// Constant phase offset \[rad\], common to all elements.
    Constant(f64),
}

impl PhaseTerm {
    /// Evaluate this term at `position` \[m\], returning phase \[rad\].
    #[must_use]
    pub fn phase(&self, position: [f64; 3]) -> f64 {
        match *self {
            Self::Focusing {
                target,
                wavenumber,
                reference,
            } => {
                let r = distance(position, target);
                wavenumber * (r - reference.unwrap_or(0.0))
            }
            Self::Helical {
                charge,
                centre,
                axis,
                reference,
            } => {
                if charge == 0 {
                    return 0.0;
                }
                let theta = azimuth(position, centre, axis, reference);
                f64::from(charge) * theta
            }
            Self::Linear { gradient } => {
                gradient[0] * position[0] + gradient[1] * position[1] + gradient[2] * position[2]
            }
            Self::Constant(offset) => offset,
        }
    }
}

/// A phased-array phase law: the sum of its [`PhaseTerm`]s.
///
/// Build fluently:
///
/// ```
/// use kwavers_source::phased_array::PhaseLaw;
///
/// let k = 2.0 * std::f64::consts::PI * 1.0e6 / 1500.0;
/// let law = PhaseLaw::new()
///     .focusing([0.0, 0.0, 30.0e-3], k)
///     .helical(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseLaw {
    terms: Vec<PhaseTerm>,
}

impl PhaseLaw {
    /// An empty law (all phases zero).
    #[must_use]
    pub fn new() -> Self {
        Self { terms: Vec::new() }
    }

    /// Append an arbitrary term.
    #[must_use]
    pub fn with(mut self, term: PhaseTerm) -> Self {
        self.terms.push(term);
        self
    }

    /// Append an absolute focusing term `+k * R` toward `target`.
    #[must_use]
    pub fn focusing(self, target: [f64; 3], wavenumber: f64) -> Self {
        self.with(PhaseTerm::Focusing {
            target,
            wavenumber,
            reference: None,
        })
    }

    /// Append a referenced focusing term `+k * (R - reference)` toward `target`.
    #[must_use]
    pub fn focusing_referenced(self, target: [f64; 3], wavenumber: f64, reference: f64) -> Self {
        self.with(PhaseTerm::Focusing {
            target,
            wavenumber,
            reference: Some(reference),
        })
    }

    /// Append a helical term `+m * theta` about `centre`.
    ///
    /// `axis` is the vortex axis and `reference` the in-plane direction of
    /// `theta = 0`; see [`PhaseTerm::Helical`].
    #[must_use]
    pub fn helical(
        self,
        charge: i32,
        centre: [f64; 3],
        axis: [f64; 3],
        reference: [f64; 3],
    ) -> Self {
        self.with(PhaseTerm::Helical {
            charge,
            centre,
            axis,
            reference,
        })
    }

    /// Append a linear steering gradient `+g . r`.
    #[must_use]
    pub fn linear(self, gradient: [f64; 3]) -> Self {
        self.with(PhaseTerm::Linear { gradient })
    }

    /// Append a constant phase offset.
    #[must_use]
    pub fn constant(self, phase: f64) -> Self {
        self.with(PhaseTerm::Constant(phase))
    }

    /// The terms of this law, in evaluation order.
    #[must_use]
    pub fn terms(&self) -> &[PhaseTerm] {
        &self.terms
    }

    /// Total phase \[rad\] at `position` \[m\]: the sum of all terms.
    #[must_use]
    pub fn phase(&self, position: [f64; 3]) -> f64 {
        self.terms.iter().map(|term| term.phase(position)).sum()
    }
}

/// Euclidean distance between two points \[m\].
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt()
}

/// Azimuth of `position` about `centre` in the plane perpendicular to
/// `axis`, measured from `reference` toward `axis x reference`.
///
/// Returns 0 when the position projects onto the centre (azimuth
/// undefined), matching the campaigns' centre-element guard.
fn azimuth(position: [f64; 3], centre: [f64; 3], axis: [f64; 3], reference: [f64; 3]) -> f64 {
    let axis = normalize(axis);
    // u: reference projected perpendicular to the axis, normalised.
    let along = dot(reference, axis);
    let u = [
        reference[0] - along * axis[0],
        reference[1] - along * axis[1],
        reference[2] - along * axis[2],
    ];
    let u_len = norm(u);
    if u_len == 0.0 {
        return 0.0;
    }
    let u = [u[0] / u_len, u[1] / u_len, u[2] / u_len];
    // v = axis x u completes the right-handed in-plane basis.
    let v = cross(axis, u);
    let p = [
        position[0] - centre[0],
        position[1] - centre[1],
        position[2] - centre[2],
    ];
    let (x, y) = (dot(p, u), dot(p, v));
    if x == 0.0 && y == 0.0 {
        return 0.0;
    }
    y.atan2(x)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = norm(a);
    if n == 0.0 {
        return a;
    }
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Wavenumber `k = 2 * pi * f / c` [rad/m] for frequency `f` \[Hz\] in a
/// medium of sound speed `c` [m/s].
#[must_use]
pub fn wavenumber(frequency: f64, sound_speed: f64) -> f64 {
    TAU * frequency / sound_speed
}
