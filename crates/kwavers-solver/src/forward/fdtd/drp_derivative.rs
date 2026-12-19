//! DRP derivative operator for the staggered FDTD path (Pinton
//! 2026, arXiv:2612.01936, §3), alongside the classical Taylor
//! operator (`leto_ops::StaggeredLeapfrog3D`, still the default).
//!
//! # The stencil
//!
//! The gradient along axis `j` at the face stored at cell `i`
//! (the face between cells `i` and `i + ê_j`) is the paper's
//! Eq. (6), verbatim:
//!
//! ```text
//! (G_j p)[i] = (1/h) [ Σ_m a_m ( p[i+(m+1)ê_j] − p[i−m ê_j] )
//!     + d22 Σ_{l≠j} ( p[i+ê_j+ê_l] − p[i+ê_l] + p[i+ê_j−ê_l] − p[i−ê_l] )
//!     + d32 Σ_{l≠j} ( p[i+2ê_j+2ê_l] − p[i−ê_j+2ê_l]
//!                   + p[i+2ê_j−2ê_l] − p[i−ê_j−2ê_l] ) ]
//! ```
//!
//! with the coefficients drawn from the shipped tables in
//! `kwavers_grid::operators::drp` — selected by dimension and
//! Courant zone at construction, never by hand at a call site.
//!
//! # Boundary convention and adjointness
//!
//! Indices outside the grid are read through the same mirror
//! reflection the Taylor operator uses (even extension about the
//! cell centres), so the two operators differ only in their
//! interior symbols, not in their boundary treatment. The
//! divergence is the **exact negative transpose** of this gradient
//! under that extension: it is computed by scattering each face's
//! stencil taps back onto the cells they read, folded through the
//! reflection. `⟨Gp, v⟩ = −⟨p, Dv⟩` therefore holds to round-off
//! on the whole grid, boundary cells included — the property the
//! leapfrog's energy behaviour rests on (KW-SOL-081), and the
//! property the adjointness test below pins.
//!
//! Degenerate axes (extent 1, e.g. the `z` axis of a 2D run) are
//! excluded from the transverse sums and carry a zero derivative:
//! folding a rhombus tap through a length-1 axis would inject a
//! spurious axial difference into the in-plane gradients. The
//! operator's dimension is the count of non-degenerate axes and is
//! checked against the coefficient set at construction — the A4
//! trap (a d=2 set in a d=3 run is a +0.415% sound-speed bias) is
//! refused there, not discovered in results.
//!
//! # Cost note
//!
//! This is the straightforward gather/scatter form: exactness of
//! the adjoint pair first. The Taylor path remains the default;
//! DRP is selected when its dispersion relation (≤ 2.08° worst
//! phase error at the design ppw, against 36 ppw for the classical
//! sets under the same metric) is what the run is buying.

use kwavers_core::error::KwaversResult;
use kwavers_grid::operators::DrpCoefficientSet;
use leto::{ArrayView3, ArrayViewMut3};
use leto_ops::Axis;

/// Mirror reflection of an index about the cell centres of an axis
/// of length `n` (the Taylor operator's convention): `−1 → 0`,
/// `−2 → 1`, `n → n−1`, `n+1 → n−2`, folded repeatedly.
fn reflect(mut m: isize, n: usize) -> usize {
    let n = n as isize;
    loop {
        if m < 0 {
            m = -1 - m;
        } else if m >= n {
            m = 2 * n - 1 - m;
        } else {
            return m as usize;
        }
    }
}

/// The DRP gradient/divergence pair for one coefficient set on one
/// grid shape.
#[derive(Debug, Clone)]
pub struct DrpDerivative {
    coeffs: DrpCoefficientSet,
    /// `1 / h`; the tables assume one spacing on every axis
    /// (enforced at solver construction).
    inv_h: f64,
    /// Grid shape `[nx, ny, nz]` the operator was built for.
    shape: [usize; 3],
    /// Non-degenerate axes (extent > 1). Transverse sums and
    /// derivatives run over these only.
    active: [bool; 3],
}

impl DrpDerivative {
    /// Build the operator for a grid of the given shape and uniform
    /// spacing.
    ///
    /// # Errors
    /// The coefficient set's dimension is checked against the
    /// shape's effective dimension (count of axes with extent > 1)
    /// via [`DrpCoefficientSet::require_dimension`] — a mismatch is
    /// refused here.
    pub fn new(coeffs: DrpCoefficientSet, dx: f64, shape: [usize; 3]) -> KwaversResult<Self> {
        let active = [shape[0] > 1, shape[1] > 1, shape[2] > 1];
        let dimension = active.iter().filter(|a| **a).count();
        coeffs.require_dimension(dimension)?;
        Ok(Self {
            coeffs,
            inv_h: 1.0 / dx,
            shape,
            active,
        })
    }

    /// The coefficient set this operator carries.
    #[must_use]
    pub fn coefficients(&self) -> &DrpCoefficientSet {
        &self.coeffs
    }

    /// Flat index of `(i, j, k)` in a standard-layout array of this
    /// operator's shape.
    #[inline]
    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.shape[1] + j) * self.shape[2] + k
    }

    /// Read `p` at a possibly out-of-range multi-index, folded
    /// through the per-axis reflection.
    #[inline]
    fn read(&self, p: &[f64], i: isize, j: isize, k: isize) -> f64 {
        let ii = reflect(i, self.shape[0]);
        let jj = reflect(j, self.shape[1]);
        let kk = reflect(k, self.shape[2]);
        p[self.idx(ii, jj, kk)]
    }

    /// The stencil taps of the gradient along `axis` at face
    /// `(i, j, k)`, as `(di, dj, dk, weight)` quadruples (weights
    /// without the `1/h` factor). Shared by the gather (gradient)
    /// and scatter (divergence) forms so the pair cannot drift.
    fn taps(&self, axis: usize, i: isize, j: isize, k: isize) -> Vec<(isize, isize, isize, f64)> {
        let c = self.coeffs.stencil();
        let mut out: Vec<(isize, isize, isize, f64)> = Vec::with_capacity(48);
        let base = [i, j, k];
        let mut push = |off: [isize; 3], w: f64| {
            out.push((base[0] + off[0], base[1] + off[1], base[2] + off[2], w));
        };
        // Axial rhombus spine: a_m (p[i+(m+1)e_j] − p[i−m e_j]).
        for (m, &a) in c.a.iter().enumerate() {
            let m = m as isize;
            let mut hi = [0isize; 3];
            hi[axis] = m + 1;
            let mut lo = [0isize; 3];
            lo[axis] = -m;
            push(hi, a);
            push(lo, -a);
        }
        // Transverse rhombi over the active axes l ≠ j. Eq. (6)'s
        // per-l bracket already contains both transverse signs
        // (+ê_l and −ê_l terms); iterating over a sign on top of it
        // would double-count the rhombus — the linear-field test
        // pins exactly that (an s-loop here inflates the low-k sum
        // by (d−1)(2·d22 + 6·d32), +0.76% on the r = 0.2 set).
        for l in 0..3 {
            if l == axis || !self.active[l] {
                continue;
            }
            if c.d22 != 0.0 {
                let mut o = [0isize; 3];
                o[axis] = 1;
                o[l] = 1;
                push(o, c.d22);
                let mut o = [0isize; 3];
                o[l] = 1;
                push(o, -c.d22);
                let mut o = [0isize; 3];
                o[axis] = 1;
                o[l] = -1;
                push(o, c.d22);
                let mut o = [0isize; 3];
                o[l] = -1;
                push(o, -c.d22);
            }
            if c.d32 != 0.0 {
                let mut o = [0isize; 3];
                o[axis] = 2;
                o[l] = 2;
                push(o, c.d32);
                let mut o = [0isize; 3];
                o[axis] = -1;
                o[l] = 2;
                push(o, -c.d32);
                let mut o = [0isize; 3];
                o[axis] = 2;
                o[l] = -2;
                push(o, c.d32);
                let mut o = [0isize; 3];
                o[axis] = -1;
                o[l] = -2;
                push(o, -c.d32);
            }
        }
        out
    }

    /// Gradient of `p` along `axis` at every face, written into
    /// `out` (same shape and storage convention as the Taylor
    /// operator's `gradient_into`).
    ///
    /// # Panics
    /// Panics if either array is not in standard (contiguous)
    /// layout or does not have this operator's grid shape — solver
    /// invariants, not runtime conditions.
    pub fn gradient_into(&self, axis: Axis, p: ArrayView3<f64>, mut out: ArrayViewMut3<f64>) {
        let axis = axis.index();
        let ps = p.as_slice().expect("invariant: contiguous pressure");
        let os = out.as_mut_slice().expect("invariant: contiguous output");
        if !self.active[axis] {
            os.fill(0.0);
            return;
        }
        let [nx, ny, nz] = self.shape;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let mut acc = 0.0;
                    for (ti, tj, tk, w) in self.taps(axis, i as isize, j as isize, k as isize) {
                        acc += w * self.read(ps, ti, tj, tk);
                    }
                    let id = self.idx(i, j, k);
                    os[id] = acc * self.inv_h;
                }
            }
        }
    }

    /// Divergence contribution of the velocity component along
    /// `axis`: the exact negative transpose of
    /// [`Self::gradient_into`], computed by scattering the gradient
    /// stencil's taps back onto the cells they read.
    ///
    /// # Panics
    /// Panics if either array is not in standard (contiguous)
    /// layout or does not have this operator's grid shape — solver
    /// invariants, not runtime conditions.
    pub fn divergence_into(&self, axis: Axis, v: ArrayView3<f64>, mut out: ArrayViewMut3<f64>) {
        let axis = axis.index();
        let vs = v.as_slice().expect("invariant: contiguous velocity");
        let os = out.as_mut_slice().expect("invariant: contiguous output");
        os.fill(0.0);
        if !self.active[axis] {
            return;
        }
        let [nx, ny, nz] = self.shape;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let vf = vs[self.idx(i, j, k)];
                    if vf == 0.0 {
                        continue;
                    }
                    for (ti, tj, tk, w) in self.taps(axis, i as isize, j as isize, k as isize) {
                        let ii = reflect(ti, nx);
                        let jj = reflect(tj, ny);
                        let kk = reflect(tk, nz);
                        let id = self.idx(ii, jj, kk);
                        os[id] -= w * vf * self.inv_h;
                    }
                }
            }
        }
    }

    /// Fused velocity update for one component:
    /// `v ← v − (Δt/ρ)·(G p)` in a single pass, the DRP counterpart
    /// of the Taylor operator's `map_gradient_into` fast path.
    ///
    /// # Panics
    /// Panics if any array is not in standard (contiguous) layout
    /// or does not have this operator's grid shape — solver
    /// invariants, not runtime conditions.
    pub fn update_velocity_component(
        &self,
        axis: Axis,
        p: ArrayView3<f64>,
        rho: ArrayView3<f64>,
        mut vel: ArrayViewMut3<f64>,
        dt: f64,
    ) {
        let axis_i = axis.index();
        let ps = p.as_slice().expect("invariant: contiguous pressure");
        let rs = rho.as_slice().expect("invariant: contiguous density");
        let vs = vel.as_mut_slice().expect("invariant: contiguous velocity");
        if !self.active[axis_i] {
            return;
        }
        let [nx, ny, nz] = self.shape;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let id = self.idx(i, j, k);
                    let r = rs[id];
                    if r <= 1e-9 {
                        continue;
                    }
                    let mut acc = 0.0;
                    for (ti, tj, tk, w) in self.taps(axis_i, i as isize, j as isize, k as isize) {
                        acc += w * self.read(ps, ti, tj, tk);
                    }
                    vs[id] -= dt / r * (acc * self.inv_h);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_grid::operators::DrpCoefficientSet;
    use leto::Array3;

    fn coeffs(dimension: usize) -> DrpCoefficientSet {
        DrpCoefficientSet::from_table(
            dimension,
            kwavers_grid::operators::DrpStencilClass::OneRhombus,
            0.2,
        )
        .unwrap()
    }

    /// Deterministic pseudo-random field (xorshift), values in
    /// (−1, 1).
    fn random_field(shape: [usize; 3], mut state: u64) -> Array3<f64> {
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 2000) as f64 / 1000.0 - 1.0
        };
        Array3::from_shape_fn((shape[0], shape[1], shape[2]), |_| next())
    }

    fn dot(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    /// The adjointness identity the leapfrog's energy behaviour
    /// rests on: ⟨Gp, v⟩ + ⟨p, Dv⟩ = 0 to round-off, on grids whose
    /// cells are mostly boundary cells (small sizes, halo 8) — the
    /// case a naive boundary closure breaks.
    #[test]
    fn gradient_divergence_are_exact_negative_adjoints() {
        for (shape, dim) in [([9usize, 8, 7], 3usize), ([9, 8, 1], 2), ([6, 5, 4], 3)] {
            let op = DrpDerivative::new(coeffs(dim), 1e-4, shape).unwrap();
            for axis in [Axis::X, Axis::Y, Axis::Z] {
                let p = random_field(shape, 0x1234_5678 + dim as u64);
                let v = random_field(shape, 0x9abc_def0 + dim as u64);
                let mut g = Array3::zeros((shape[0], shape[1], shape[2]));
                let mut d = Array3::zeros((shape[0], shape[1], shape[2]));
                op.gradient_into(axis, p.view(), g.view_mut());
                op.divergence_into(axis, v.view(), d.view_mut());
                let lhs = dot(&g, &v) + dot(&p, &d);
                let scale = dot(&g, &v).abs().max(1.0);
                assert!(
                    lhs.abs() / scale < 1e-10,
                    "shape {shape:?} axis {axis:?}: adjoint residual {lhs:e}"
                );
            }
        }
    }

    /// A constant pressure field has zero gradient everywhere,
    /// boundary cells included (the reflected extension of a
    /// constant is the constant; the axial and rhombus differences
    /// all cancel) — and the low-wavenumber identity of the table
    /// makes a linear field's gradient exact in the interior.
    #[test]
    fn constant_and_linear_fields() {
        let shape = [24usize, 22, 20];
        let op = DrpDerivative::new(coeffs(3), 1e-4, shape).unwrap();
        let p = Array3::from_elem((shape[0], shape[1], shape[2]), 3.25);
        let mut g = Array3::zeros((shape[0], shape[1], shape[2]));
        op.gradient_into(Axis::X, p.view(), g.view_mut());
        assert!(g.iter().all(|x| x.abs() < 1e-9), "constant field gradient");

        // p = x (in index units): interior gradient = 1/h * (h * 1) = 1/dx * dx = ...
        // p varies by 1 per cell, so dp/dx = 1/dx * 1 = inv_h.
        let p = Array3::from_shape_fn((shape[0], shape[1], shape[2]), |[i, _, _]| i as f64);
        op.gradient_into(Axis::X, p.view(), g.view_mut());
        for i in 9..shape[0] - 9 {
            for j in 9..shape[1] - 9 {
                for k in 9..shape[2] - 9 {
                    assert!(
                        (g[[i, j, k]] - 1.0e4).abs() / 1.0e4 < 1e-9,
                        "linear field gradient at ({i},{j},{k}): {}",
                        g[[i, j, k]]
                    );
                }
            }
        }
    }

    /// The A4 trap at the operator level: a d=2 set refuses a 3D
    /// shape and vice versa.
    #[test]
    fn dimension_mismatch_refused() {
        assert!(DrpDerivative::new(coeffs(2), 1e-4, [10, 10, 10]).is_err());
        assert!(DrpDerivative::new(coeffs(3), 1e-4, [10, 10, 1]).is_err());
        assert!(DrpDerivative::new(coeffs(2), 1e-4, [10, 10, 1]).is_ok());
    }

    /// The fused velocity update equals gradient-then-update,
    /// cell for cell.
    #[test]
    fn fused_velocity_update_matches_unfused() {
        let shape = [12usize, 11, 10];
        let op = DrpDerivative::new(coeffs(3), 2e-4, shape).unwrap();
        let p = random_field(shape, 42);
        let rho: Array3<f64> = Array3::from_elem((shape[0], shape[1], shape[2]), 1000.0);
        let mut g: Array3<f64> = Array3::zeros((shape[0], shape[1], shape[2]));
        op.gradient_into(Axis::Y, p.view(), g.view_mut());
        let dt = 1e-8;
        let mut v_ref: Array3<f64> = Array3::zeros((shape[0], shape[1], shape[2]));
        for (v, gv) in v_ref.iter_mut().zip(g.iter()) {
            *v -= dt / 1000.0 * gv;
        }
        let mut v_fused: Array3<f64> = Array3::zeros((shape[0], shape[1], shape[2]));
        op.update_velocity_component(Axis::Y, p.view(), rho.view(), v_fused.view_mut(), dt);
        let v_ref_s = v_ref.as_slice().unwrap();
        let v_fused_s = v_fused.as_slice().unwrap();
        for id in 0..v_ref_s.len() {
            let d: f64 = (v_ref_s[id] - v_fused_s[id]).abs();
            assert!(
                d < 1e-12,
                "fused {} vs unfused {}",
                v_fused_s[id],
                v_ref_s[id]
            );
        }
    }
}
