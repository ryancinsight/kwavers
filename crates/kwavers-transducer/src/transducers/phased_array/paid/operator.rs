//! The array propagation operator `H` of Eqs. 2–3.
//!
//! For a linear array of `N_e` elements and `M` field points in the
//! `z > 0` half-plane, the harmonic pressure field of a drive vector
//! `u` (per-element complex normal velocities) is
//!
//! ```text
//! p = H u,   H_mn = (i/4) H_0^{(1)}(k d_mn),   d_mn = |r_m - r'_n|.
//! ```
//!
//! Element directivity follows the paper (§2.1): each element is split
//! into `N = 15` sub-elements with matching amplitude and phase, and
//! the element's kernel entry is the mean of its sub-element kernels.
//! Averaging (rather than summing) fixes the element response up to the
//! global constant the paper absorbs between Eqs. 1 and 3; the
//! attainability metric of `super::metrics` is invariant to that
//! constant and the effort metric is a relative measure in the paper's
//! own terms (§2.2), reported under this convention.

use aequitas::systems::si::quantities::{Frequency, Length, Velocity};
use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond};
use eunomia::Complex;
use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use kwavers_core::validation::validate_positive_finite;
use leto::Array2;

use super::kernel::hankel1_0;

/// Sub-elements per element used by the paper (§2.1).
pub const PAPER_SUB_ELEMENTS: usize = 15;

/// Smallest admissible element-to-field-point distance (m). The 2D
/// Green's function is singular at `d = 0`; field points on the
/// aperture are outside the design model.
const MIN_DISTANCE_M: f64 = 1e-9;

/// Specification of the linear array and the harmonic design problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaidArraySpec {
    /// Number of elements `N_e`.
    pub element_count: usize,
    /// Element pitch (centre-to-centre spacing).
    pub pitch: Length<f64>,
    /// Element width (the span tiled by the sub-elements).
    pub element_width: Length<f64>,
    /// Sub-elements per element (paper: 15).
    pub sub_elements: usize,
    /// Design (centre) frequency of this harmonic problem.
    pub frequency: Frequency<f64>,
    /// Medium sound speed.
    pub sound_speed: Velocity<f64>,
}

impl PaidArraySpec {
    /// The paper's L7-4 array: 128 elements at 298 µm pitch (§3.2).
    ///
    /// The paper does not state an element width; the sub-elements tile
    /// the full pitch (contiguous elements), which is the documented
    /// default of this slice.
    #[must_use]
    pub fn l7_4(frequency: Frequency<f64>, sound_speed: Velocity<f64>) -> Self {
        Self {
            element_count: 128,
            pitch: Length::from_unit::<Meter>(298e-6),
            element_width: Length::from_unit::<Meter>(298e-6),
            sub_elements: PAPER_SUB_ELEMENTS,
            frequency,
            sound_speed,
        }
    }

    /// Wavenumber `k = 2 pi f / c` (rad/m).
    #[must_use]
    pub fn wavenumber(&self) -> f64 {
        2.0 * std::f64::consts::PI * self.frequency.in_unit::<Hertz>()
            / self.sound_speed.in_unit::<MeterPerSecond>()
    }

    /// Element centre positions `x_n` (m), array centred on `x = 0`.
    #[must_use]
    pub fn element_centers(&self) -> Vec<f64> {
        let pitch = self.pitch.in_unit::<Meter>();
        let middle = 0.5 * (self.element_count as f64 - 1.0);
        (0..self.element_count)
            .map(|n| (n as f64 - middle) * pitch)
            .collect()
    }

    /// Sub-element centre offsets (m) within one element.
    #[must_use]
    pub fn sub_element_offsets(&self) -> Vec<f64> {
        let width = self.element_width.in_unit::<Meter>();
        let count = self.sub_elements as f64;
        (0..self.sub_elements)
            .map(|s| -0.5 * width + (s as f64 + 0.5) * width / count)
            .collect()
    }

    fn validate(&self) -> KwaversResult<()> {
        if self.element_count == 0 {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "element_count".to_owned(),
                value: "0".to_owned(),
                constraint: "must be at least 1".to_owned(),
            }));
        }
        if self.sub_elements == 0 {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "sub_elements".to_owned(),
                value: "0".to_owned(),
                constraint: "must be at least 1".to_owned(),
            }));
        }
        validate_positive_finite(
            "pitch",
            self.pitch.in_unit::<Meter>(),
            "pitch must be positive and finite",
        )?;
        validate_positive_finite(
            "element_width",
            self.element_width.in_unit::<Meter>(),
            "element width must be positive and finite",
        )?;
        validate_positive_finite(
            "frequency",
            self.frequency.in_unit::<Hertz>(),
            "frequency must be positive and finite",
        )?;
        validate_positive_finite(
            "sound_speed",
            self.sound_speed.in_unit::<MeterPerSecond>(),
            "sound speed must be positive and finite",
        )?;
        Ok(())
    }
}

/// A regular 2D field grid in the imaging plane (`x` lateral, `z`
/// axial depth). Points are ordered with `x` fastest:
/// `m = iz * nx + ix`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaidFieldGrid {
    /// Lateral coordinate of the first column.
    pub origin_x: Length<f64>,
    /// Axial coordinate of the first row.
    pub origin_z: Length<f64>,
    /// Grid spacing (same in `x` and `z`).
    pub spacing: Length<f64>,
    /// Number of lateral samples.
    pub nx: usize,
    /// Number of axial samples.
    pub nz: usize,
}

impl PaidFieldGrid {
    /// Number of field points `M = nx * nz`.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.nx * self.nz
    }

    /// Field-point coordinates `(x, z)` in metres, `x` fastest.
    #[must_use]
    pub fn points(&self) -> Vec<[f64; 2]> {
        let dx = self.spacing.in_unit::<Meter>();
        let x0 = self.origin_x.in_unit::<Meter>();
        let z0 = self.origin_z.in_unit::<Meter>();
        let mut points = Vec::with_capacity(self.point_count());
        for iz in 0..self.nz {
            for ix in 0..self.nx {
                points.push([x0 + ix as f64 * dx, z0 + iz as f64 * dx]);
            }
        }
        points
    }

    fn validate(&self) -> KwaversResult<()> {
        if self.nx == 0 || self.nz == 0 {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "field_grid".to_owned(),
                value: format!("{}x{}", self.nx, self.nz),
                constraint: "grid dimensions must be at least 1".to_owned(),
            }));
        }
        validate_positive_finite(
            "spacing",
            self.spacing.in_unit::<Meter>(),
            "grid spacing must be positive and finite",
        )?;
        Ok(())
    }
}

/// Kernel row for one field point: the sub-element-averaged
/// `(i/4) H_0^{(1)}(k d)` response of every element.
///
/// # Errors
///
/// Returns `KwaversError::Config` if the point coincides with a
/// sub-element position (the Green's function is singular there).
pub fn element_response(spec: &PaidArraySpec, point: [f64; 2]) -> KwaversResult<Vec<Complex<f64>>> {
    let k = spec.wavenumber();
    let centers = spec.element_centers();
    let offsets = spec.sub_element_offsets();
    let scale = Complex::new(0.0, 0.25) / (spec.sub_elements as f64);
    let mut row = Vec::with_capacity(spec.element_count);
    for center in centers {
        let mut sum = Complex::new(0.0, 0.0);
        for offset in &offsets {
            let dx = point[0] - (center + offset);
            let d = (dx * dx + point[1] * point[1]).sqrt();
            if d < MIN_DISTANCE_M {
                return Err(KwaversError::Config(ConfigError::InvalidValue {
                    parameter: "field_point".to_owned(),
                    value: format!("({:.6}, {:.6})", point[0], point[1]),
                    constraint: "field points must not coincide with the aperture".to_owned(),
                }));
            }
            sum += hankel1_0(k * d);
        }
        row.push(scale * sum);
    }
    Ok(row)
}

/// The propagation operator `H` (Eq. 2) for one harmonic problem.
#[derive(Debug, Clone)]
pub struct PropagationOperator {
    matrix: Array2<Complex<f64>>,
    point_count: usize,
    element_count: usize,
}

impl PropagationOperator {
    /// Build `H` for the array over the field grid.
    ///
    /// # Errors
    ///
    /// Returns `KwaversError::Config` for non-physical spec/grid
    /// values or a field point on the aperture.
    pub fn build(spec: &PaidArraySpec, grid: &PaidFieldGrid) -> KwaversResult<Self> {
        spec.validate()?;
        grid.validate()?;
        let points = grid.points();
        let mut matrix =
            Array2::from_elem([points.len(), spec.element_count], Complex::new(0.0, 0.0));
        for (m, point) in points.iter().enumerate() {
            let row = element_response(spec, *point)?;
            for (n, value) in row.into_iter().enumerate() {
                matrix[[m, n]] = value;
            }
        }
        Ok(Self {
            matrix,
            point_count: points.len(),
            element_count: spec.element_count,
        })
    }

    /// The dense operator, `M x N_e`.
    #[must_use]
    pub fn matrix(&self) -> &Array2<Complex<f64>> {
        &self.matrix
    }

    /// Number of field points `M`.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.point_count
    }

    /// Number of elements `N_e`.
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.element_count
    }

    /// Forward action `p = H u` (Eq. 2).
    ///
    /// # Panics
    ///
    /// Panics if `drives.len() != element_count` (a programming error,
    /// checked by `debug_assert` in the length contract of this API:
    /// callers pass one drive per element).
    #[must_use]
    pub fn field(&self, drives: &[Complex<f64>]) -> Vec<Complex<f64>> {
        assert_eq!(
            drives.len(),
            self.element_count,
            "one drive per element required"
        );
        let mut out = vec![Complex::new(0.0, 0.0); self.point_count];
        for m in 0..self.point_count {
            let mut acc = Complex::new(0.0, 0.0);
            for n in 0..self.element_count {
                acc += self.matrix[[m, n]] * drives[n];
            }
            out[m] = acc;
        }
        out
    }

    /// Adjoint action `u = H^dagger p`.
    ///
    /// # Panics
    ///
    /// Panics if `field.len() != point_count`.
    #[must_use]
    pub fn adjoint(&self, field: &[Complex<f64>]) -> Vec<Complex<f64>> {
        assert_eq!(field.len(), self.point_count, "one value per field point");
        let mut out = vec![Complex::new(0.0, 0.0); self.element_count];
        for n in 0..self.element_count {
            let mut acc = Complex::new(0.0, 0.0);
            for m in 0..self.point_count {
                acc += self.matrix[[m, n]].conj() * field[m];
            }
            out[n] = acc;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{element_response, PaidArraySpec, PaidFieldGrid, PropagationOperator};
    use aequitas::systems::si::quantities::{Frequency, Length, Velocity};
    use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond};
    use eunomia::Complex;

    fn small_spec() -> PaidArraySpec {
        PaidArraySpec {
            element_count: 8,
            pitch: Length::from_unit::<Meter>(300e-6),
            element_width: Length::from_unit::<Meter>(270e-6),
            sub_elements: 15,
            frequency: Frequency::from_unit::<Hertz>(5.0e6),
            sound_speed: Velocity::from_unit::<MeterPerSecond>(1500.0),
        }
    }

    fn small_grid() -> PaidFieldGrid {
        PaidFieldGrid {
            origin_x: Length::from_unit::<Meter>(-2e-3),
            origin_z: Length::from_unit::<Meter>(10e-3),
            spacing: Length::from_unit::<Meter>(200e-6),
            nx: 21,
            nz: 11,
        }
    }

    #[test]
    fn l7_4_preset_matches_the_paper() {
        let spec = PaidArraySpec::l7_4(
            Frequency::from_unit::<Hertz>(5.2e6),
            Velocity::from_unit::<MeterPerSecond>(1500.0),
        );
        assert_eq!(spec.element_count, 128);
        assert_eq!(spec.sub_elements, 15);
        let centers = spec.element_centers();
        assert_eq!(centers.len(), 128);
        assert!((centers[0] + 63.5 * 298e-6).abs() < 1e-15);
        assert!((centers[127] - 63.5 * 298e-6).abs() < 1e-15);
    }

    #[test]
    fn single_element_response_is_the_kernel_mean() {
        let mut spec = small_spec();
        spec.element_count = 1;
        spec.element_width = spec.pitch;
        let point = [0.0, 25e-3];
        let row = element_response(&spec, point).expect("valid point");
        assert_eq!(row.len(), 1);
        // With one element centred on the axis, the row is the mean of
        // (i/4) H_0^{(1)}(k d_s) over the sub-elements; recompute it
        // directly from the kernel definition.
        let k = spec.wavenumber();
        let mut expected = Complex::new(0.0, 0.0);
        for offset in spec.sub_element_offsets() {
            let d = (offset * offset + point[1] * point[1]).sqrt();
            expected += super::super::kernel::hankel1_0(k * d);
        }
        expected = Complex::new(0.0, 0.25) * expected / 15.0;
        assert!((row[0] - expected).norm() < 1e-12);
    }

    #[test]
    fn adjoint_is_the_conjugate_transpose_action() {
        let op = PropagationOperator::build(&small_spec(), &small_grid()).expect("operator");
        let drives: Vec<Complex<f64>> = (0..op.element_count())
            .map(|n| Complex::new(0.1 * n as f64 - 0.3, 0.05 * (n as f64).sin()))
            .collect();
        let weights: Vec<Complex<f64>> = (0..op.point_count())
            .map(|m| Complex::new(0.02 * (m as f64).cos(), -0.01 * (m as f64).sin()))
            .collect();
        // <H u, w> == <u, H^dagger w> for the standard inner product.
        let field = op.field(&drives);
        let lhs: Complex<f64> = field.iter().zip(&weights).map(|(p, w)| p.conj() * *w).sum();
        let back = op.adjoint(&weights);
        let rhs: Complex<f64> = drives.iter().zip(&back).map(|(u, b)| u.conj() * *b).sum();
        assert!((lhs - rhs).norm() < 1e-9, "<Hu,w>={lhs}, <u,H+w>={rhs}");
    }

    #[test]
    fn field_point_on_the_aperture_is_rejected() {
        let spec = small_spec();
        // Element 3's centre (-150 um) carries a sub-element exactly
        // (odd sub-element count), so this point is at zero distance.
        let result = element_response(&spec, [-150e-6, 0.0]);
        assert!(result.is_err());
    }

    #[test]
    fn invalid_spec_is_rejected() {
        let mut spec = small_spec();
        spec.element_count = 0;
        assert!(PropagationOperator::build(&spec, &small_grid()).is_err());
        let mut spec = small_spec();
        spec.frequency = Frequency::from_unit::<Hertz>(-1.0);
        assert!(PropagationOperator::build(&spec, &small_grid()).is_err());
    }
}
