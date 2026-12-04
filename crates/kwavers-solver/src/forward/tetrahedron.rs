//! Affine map of a linear (P1) tetrahedron, shared by the FEM solvers.
//!
//! The map `x = p₀ + J ξ` has Jacobian `J = [p₁−p₀ | p₂−p₀ | p₃−p₀]`. The P1
//! shape functions are the barycentric coordinates, their physical gradients
//! are `∇φᵢ = J⁻ᵀ ∇ξᵢ`, and the element volume is `|det J| / 6`.
//!
//! Degeneracy is judged relative to the element's own size: an element is
//! flat when `|det J|` falls below a fixed fraction of `‖c₀‖‖c₁‖‖c₂‖`
//! (Hadamard's bound on `|det J|`). An absolute threshold would reject every
//! element of a fine mesh in SI units, where a 20 µm edge already gives
//! `det J ≈ 1e-14`.

type Vec3 = [f64; 3];

/// `|det J| / (‖c₀‖‖c₁‖‖c₂‖)` at or below which an element counts as flat.
///
/// The ratio is 1 for a right-angled corner and about 0.94 for a regular
/// tetrahedron, so this only rejects elements flat to round-off.
const FLATNESS_TOLERANCE: f64 = 1e-12;

/// A non-degenerate linear tetrahedron with its inverse affine map.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearTetrahedron {
    origin: Vec3,
    /// `J⁻¹`, row-major: row `k` is the physical gradient of `ξₖ₊₁`.
    inverse: [Vec3; 3],
    volume: f64,
}

impl LinearTetrahedron {
    /// Build the map for vertices `p₀..p₃`, or `None` if the element is flat.
    pub(crate) fn new(vertices: [Vec3; 4]) -> Option<Self> {
        let [p0, p1, p2, p3] = vertices;
        let c0 = sub(p1, p0);
        let c1 = sub(p2, p0);
        let c2 = sub(p3, p0);
        // Rows of the adjugate of J = [c0 | c1 | c2] are the pairwise cross
        // products of the columns, so J⁻¹ = [c1×c2; c2×c0; c0×c1] / det J.
        let r0 = cross(c1, c2);
        let r1 = cross(c2, c0);
        let r2 = cross(c0, c1);
        let det = dot(c0, r0);
        let scale = norm(c0) * norm(c1) * norm(c2);
        if !det.is_finite() || det.abs() <= FLATNESS_TOLERANCE * scale {
            return None;
        }
        let inv_det = det.recip();
        Some(Self {
            origin: p0,
            inverse: [
                scale3(r0, inv_det),
                scale3(r1, inv_det),
                scale3(r2, inv_det),
            ],
            volume: det.abs() / 6.0,
        })
    }

    /// Element volume `|det J| / 6`.
    #[cfg(test)]
    pub(crate) const fn volume(&self) -> f64 {
        self.volume
    }

    /// Physical gradients of the four P1 shape functions, `∇φᵢ = J⁻ᵀ ∇ξᵢ`.
    pub(crate) fn shape_gradients(&self) -> [Vec3; 4] {
        let [g1, g2, g3] = self.inverse;
        let g0 = [
            -(g1[0] + g2[0] + g3[0]),
            -(g1[1] + g2[1] + g3[1]),
            -(g1[2] + g2[2] + g3[2]),
        ];
        [g0, g1, g2, g3]
    }

    /// Barycentric coordinates `(φ₀, φ₁, φ₂, φ₃)` of `point`.
    pub(crate) fn barycentric(&self, point: Vec3) -> [f64; 4] {
        let offset = sub(point, self.origin);
        let [u, v, w] = self.inverse.map(|row| dot(row, offset));
        [1.0 - u - v - w, u, v, w]
    }

    /// P1 stiffness `Kᵢⱼ = V ∇φᵢ·∇φⱼ`.
    pub(crate) fn stiffness(&self) -> [[f64; 4]; 4] {
        let gradients = self.shape_gradients();
        gradients.map(|gi| gradients.map(|gj| dot(gi, gj) * self.volume))
    }

    /// P1 consistent mass `Mᵢᵢ = V/10`, `Mᵢⱼ = V/20` for `i ≠ j`.
    pub(crate) fn mass(&self) -> [[f64; 4]; 4] {
        let off = self.volume / 20.0;
        core::array::from_fn(|i| core::array::from_fn(|j| if i == j { 2.0 * off } else { off }))
    }
}

#[inline]
fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[inline]
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

#[inline]
fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
fn scale3(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[cfg(test)]
mod tests {
    use super::LinearTetrahedron;

    fn reference(h: f64) -> [[f64; 3]; 4] {
        [[0.0; 3], [h, 0.0, 0.0], [0.0, h, 0.0], [0.0, 0.0, h]]
    }

    #[test]
    fn reference_element_has_unit_gradients_and_sixth_volume() {
        let tet = LinearTetrahedron::new(reference(1.0)).expect("regular element");
        assert!((tet.volume() - 1.0 / 6.0).abs() < 1e-15);
        let expected = [
            [-1.0, -1.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        for (got, want) in tet.shape_gradients().iter().zip(expected) {
            for axis in 0..3 {
                assert!((got[axis] - want[axis]).abs() < 1e-15);
            }
        }
    }

    /// A 5 µm element (det J ≈ 1.25e-16 m³) is well shaped and must be
    /// accepted; the former absolute 1e-14 threshold rejected it.
    #[test]
    fn micrometre_elements_are_not_degenerate() {
        let h = 5e-6;
        let tet = LinearTetrahedron::new(reference(h)).expect("fine element accepted");
        assert!((tet.volume() - h * h * h / 6.0).abs() < 1e-30);
        // Gradients scale as 1/h; the stiffness rows still sum to zero.
        for row in tet.stiffness() {
            assert!(row.iter().sum::<f64>().abs() < 1e-18);
        }
    }

    #[test]
    fn flat_element_is_rejected_at_any_scale() {
        for h in [1e-6, 1.0, 1e3] {
            let flat = [[0.0; 3], [h, 0.0, 0.0], [0.0, h, 0.0], [h, h, 0.0]];
            assert!(LinearTetrahedron::new(flat).is_none(), "h = {h}");
        }
    }

    #[test]
    fn barycentric_coordinates_reproduce_the_point_and_sum_to_one() {
        let vertices = [
            [0.1, 0.2, 0.3],
            [1.3, 0.1, 0.2],
            [0.4, 1.5, 0.1],
            [0.2, 0.3, 1.7],
        ];
        let tet = LinearTetrahedron::new(vertices).expect("element");
        let point = [0.4, 0.5, 0.6];
        let weights = tet.barycentric(point);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        for axis in 0..3 {
            let rebuilt: f64 = weights.iter().zip(vertices).map(|(w, p)| w * p[axis]).sum();
            assert!((rebuilt - point[axis]).abs() < 1e-14);
        }
        // Mass matrix integrates to the volume: Σᵢⱼ Mᵢⱼ = V.
        let total: f64 = tet.mass().iter().flatten().sum();
        assert!((total - tet.volume()).abs() < 1e-14);
    }
}
