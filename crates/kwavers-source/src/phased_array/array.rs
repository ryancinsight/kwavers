//! The [`PhasedArray`] type: elements, phase law and drive waveform, with its
//! aperture constructors, builders and per-element queries.

use super::vector3::{distance, dot, norm, normalize, offset, plane_basis};
use super::{ArrayElement, Directivity, DriveWaveform, PhaseLaw, PhaseTerm, RingSpec};
use crate::SourceMode;
use kwavers_signal::{window_value, SignalWindowType};

/// A phased array: elements + phase law + shared drive waveform, lowered
/// to a [`crate::GridSource`] for the solvers.
///
/// Construct from explicit elements with [`PhasedArray::new`], from
/// positions with [`PhasedArray::from_positions`], or from a parametric
/// aperture with [`PhasedArray::disc`], [`PhasedArray::grid_aperture`] or
/// [`PhasedArray::rings`]. The parametric constructors install an empty
/// phase law and a placeholder 1 Hz unit waveform; set the real law and
/// waveform with [`PhasedArray::with_phase_law`] and
/// [`PhasedArray::with_waveform`] before lowering.
#[derive(Clone, Debug)]
pub struct PhasedArray {
    pub(crate) elements: Vec<ArrayElement>,
    pub(crate) phase_law: PhaseLaw,
    pub(crate) waveform: DriveWaveform,
    pub(crate) directivity: Directivity,
    pub(crate) directivity_target: Option<[f64; 3]>,
    pub(crate) mode: SourceMode,
}

impl PhasedArray {
    /// An array from explicit elements, a phase law and a drive waveform.
    #[must_use]
    pub fn new(elements: Vec<ArrayElement>, phase_law: PhaseLaw, waveform: DriveWaveform) -> Self {
        Self {
            elements,
            phase_law,
            waveform,
            directivity: Directivity::Omnidirectional,
            directivity_target: None,
            mode: SourceMode::Additive,
        }
    }

    /// An array of point elements at the given positions \[m\], radiating
    /// along `+z`, with the given phase law and waveform.
    #[must_use]
    pub fn from_positions(
        positions: impl IntoIterator<Item = [f64; 3]>,
        phase_law: PhaseLaw,
        waveform: DriveWaveform,
    ) -> Self {
        let elements = positions.into_iter().map(ArrayElement::new).collect();
        Self::new(elements, phase_law, waveform)
    }

    /// A disc aperture: a square lattice of pitch `pitch` \[m\] clipped to
    /// the disc of `radius` \[m\] about `centre`, in the plane through
    /// `centre` perpendicular to `normal`. Element normals are `normal`.
    ///
    /// The lattice includes every integer offset `(a, b)` with
    /// `a^2 + b^2 <= (radius / pitch)^2` (a small tolerance admits exact
    /// boundary ratios such as 12 mm / 1.5 mm = 8, which yields the
    /// steered-vortex audit's 197 elements).
    #[must_use]
    pub fn disc(centre: [f64; 3], normal: [f64; 3], radius: f64, pitch: f64) -> Self {
        let (u, v) = plane_basis(normal);
        let n = normalize(normal);
        let extent = (radius / pitch).ceil() as i32;
        let limit = (radius / pitch).powi(2) + 1e-9;
        let mut elements = Vec::new();
        for a in -extent..=extent {
            for b in -extent..=extent {
                if f64::from(a * a + b * b) > limit {
                    continue;
                }
                let position = offset(centre, u, v, pitch * f64::from(a), pitch * f64::from(b));
                elements.push(ArrayElement::new(position).with_normal(n));
            }
        }
        Self::placeholder(elements)
    }

    /// A rectangular aperture: `count_x` by `count_y` elements at pitches
    /// `pitch_x` / `pitch_y` \[m\], centred on `centre` in the plane
    /// perpendicular to `normal` (the `u` direction is the projection of
    /// `+x` onto that plane). Element normals are `normal`.
    #[must_use]
    pub fn grid_aperture(
        centre: [f64; 3],
        normal: [f64; 3],
        count_x: usize,
        count_y: usize,
        pitch_x: f64,
        pitch_y: f64,
    ) -> Self {
        let (u, v) = plane_basis(normal);
        let n = normalize(normal);
        let mut elements = Vec::with_capacity(count_x * count_y);
        for j in 0..count_y {
            for i in 0..count_x {
                let du = (f64::from(i as i32) - f64::from(count_x as i32 - 1) / 2.0) * pitch_x;
                let dv = (f64::from(j as i32) - f64::from(count_y as i32 - 1) / 2.0) * pitch_y;
                elements.push(ArrayElement::new(offset(centre, u, v, du, dv)).with_normal(n));
            }
        }
        Self::placeholder(elements)
    }

    /// A concentric-ring aperture about `centre` in the plane
    /// perpendicular to `normal`. A ring of radius 0 contributes a single
    /// centre element. Element normals are `normal`.
    #[must_use]
    pub fn rings(centre: [f64; 3], normal: [f64; 3], rings: &[RingSpec]) -> Self {
        let (u, v) = plane_basis(normal);
        let n = normalize(normal);
        let mut elements = Vec::new();
        for ring in rings {
            if ring.radius == 0.0 || ring.count == 0 {
                elements.push(ArrayElement::new(centre).with_normal(n));
                continue;
            }
            for j in 0..ring.count {
                let theta =
                    ring.angle_offset + std::f64::consts::TAU * j as f64 / ring.count as f64;
                let position = offset(
                    centre,
                    u,
                    v,
                    ring.radius * theta.cos(),
                    ring.radius * theta.sin(),
                );
                elements.push(ArrayElement::new(position).with_normal(n));
            }
        }
        Self::placeholder(elements)
    }

    /// Constructor shared by the parametric apertures: empty phase law,
    /// placeholder waveform, additive mode, omnidirectional elements.
    fn placeholder(elements: Vec<ArrayElement>) -> Self {
        Self::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0, 1.0))
    }

    /// Replace the phase law.
    #[must_use]
    pub fn with_phase_law(mut self, phase_law: PhaseLaw) -> Self {
        self.phase_law = phase_law;
        self
    }

    /// Replace the drive waveform.
    #[must_use]
    pub fn with_waveform(mut self, waveform: DriveWaveform) -> Self {
        self.waveform = waveform;
        self
    }

    /// Set the [`SourceMode`] of the lowered `GridSource`
    /// (default [`SourceMode::Additive`]).
    #[must_use]
    pub fn with_mode(mut self, mode: SourceMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set the element directivity model.
    #[must_use]
    pub fn with_directivity(mut self, directivity: Directivity) -> Self {
        self.directivity = directivity;
        self
    }

    /// Set the radiation target the directivity angle is measured
    /// against. When unset, the phase law's first focusing target is
    /// used; if the law has none, directivity is not applied.
    #[must_use]
    pub fn with_directivity_target(mut self, target: [f64; 3]) -> Self {
        self.directivity_target = Some(target);
        self
    }

    /// Point every element's normal at `point` (centre of curvature of a
    /// curved aperture). Elements coincident with `point` keep their
    /// normal.
    #[must_use]
    pub fn with_normals_toward(mut self, point: [f64; 3]) -> Self {
        for element in &mut self.elements {
            let d = [
                point[0] - element.position[0],
                point[1] - element.position[1],
                point[2] - element.position[2],
            ];
            let len = norm(d);
            if len > 0.0 {
                element.normal = [d[0] / len, d[1] / len, d[2] / len];
            }
        }
        self
    }

    /// Set every element's apodisation amplitude from a closure over
    /// `(position, index)`.
    #[must_use]
    pub fn set_amplitudes(mut self, f: impl Fn([f64; 3], usize) -> f64) -> Self {
        for (index, element) in self.elements.iter_mut().enumerate() {
            element.amplitude = f(element.position, index);
        }
        self
    }

    /// Apply a radial apodisation window about `centre`: each element's
    /// amplitude is set to `window(0.5 + 0.5 * rho)`, with `rho` the
    /// element's distance from `centre` normalised by the aperture's
    /// maximum such distance. For Hann this gives 1 at the centre falling
    /// to 0 at the rim; the campaigns' uniform weighting is
    /// [`SignalWindowType::Rectangular`].
    #[must_use]
    pub fn apply_radial_apodisation(mut self, centre: [f64; 3], kind: SignalWindowType) -> Self {
        let max_r = self
            .elements
            .iter()
            .map(|e| distance(e.position, centre))
            .fold(0.0_f64, f64::max);
        if max_r > 0.0 {
            for element in &mut self.elements {
                let rho = distance(element.position, centre) / max_r;
                element.amplitude = window_value(kind, 0.5 + 0.5 * rho);
            }
        }
        self
    }

    /// The elements of this array.
    #[must_use]
    pub fn elements(&self) -> &[ArrayElement] {
        &self.elements
    }

    /// Number of elements.
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.elements.len()
    }

    /// Element positions \[m\], in element order.
    #[must_use]
    pub fn positions(&self) -> Vec<[f64; 3]> {
        self.elements.iter().map(|e| e.position).collect()
    }

    /// The phase law.
    #[must_use]
    pub fn phase_law(&self) -> &PhaseLaw {
        &self.phase_law
    }

    /// The drive waveform.
    #[must_use]
    pub fn waveform(&self) -> &DriveWaveform {
        &self.waveform
    }

    /// Total phase \[rad\] of element `index`: its static offset plus the
    /// phase law evaluated at its position.
    #[must_use]
    pub fn element_phase(&self, index: usize) -> f64 {
        let element = &self.elements[index];
        element.phase_offset + self.phase_law.phase(element.position)
    }

    /// Total phases \[rad\] of all elements, in element order.
    #[must_use]
    pub fn phases(&self) -> Vec<f64> {
        (0..self.elements.len())
            .map(|i| self.element_phase(i))
            .collect()
    }

    /// Effective amplitude of element `index`: its apodisation weight
    /// times the directivity weight for its angle to the radiation
    /// target.
    #[must_use]
    pub fn effective_amplitude(&self, index: usize) -> f64 {
        let element = &self.elements[index];
        let directivity = match self.radiation_target() {
            Some(target) => {
                let d = [
                    target[0] - element.position[0],
                    target[1] - element.position[1],
                    target[2] - element.position[2],
                ];
                let len = norm(d);
                if len == 0.0 {
                    1.0
                } else {
                    let cos_theta = dot(element.normal, [d[0] / len, d[1] / len, d[2] / len]);
                    self.directivity.weight(cos_theta)
                }
            }
            None => 1.0,
        };
        element.amplitude * directivity
    }

    /// The point directivity angles are measured against: the explicit
    /// target if set, else the phase law's first focusing target.
    fn radiation_target(&self) -> Option<[f64; 3]> {
        if let Some(target) = self.directivity_target {
            return Some(target);
        }
        self.phase_law.terms().iter().find_map(|term| match term {
            PhaseTerm::Focusing { target, .. } => Some(*target),
            _ => None,
        })
    }
}
