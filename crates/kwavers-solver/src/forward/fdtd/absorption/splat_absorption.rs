//! SPLAT absorption state for the FDTD solver (Pinton 2026,
//! arXiv:2612.01936, §4): the stateless counterpart of
//! [`super::RelaxationAbsorption`].
//!
//! # The state audit (Stage 3 criterion C4)
//!
//! Relaxation absorption carries one persistent full-grid memory
//! field per arm, plus per-arm coefficient grids. SPLAT carries:
//!
//! * one coefficient set (four scalars) per **distinct material**
//!   on the grid,
//! * one `u32` material-index grid,
//! * **zero persistent full-grid `f64` fields** —
//!   [`SplatAbsorption::persistent_field_count`] is 0, and the C4
//!   regression test pins it.
//!
//! The ring planes used by the fused apply are work buffers in the
//! same sense as the solver's divergence scratches: they hold no
//! state between steps and are not part of the accounting, exactly
//! as the scratches are not.
//!
//! # Fused vs unfused
//!
//! The filter must be applied to `p^{n+1}` once per step. Applied
//! as a separate pass (unfused), it costs a full extra read +
//! write of the pressure grid plus a full-grid scratch copy —
//! Stage 3 measured +9.7% step time for the unfused prototype in
//! 2D. The paper's "≤ 5%" figure is a property of the **fused**
//! form, where the filter rides the pressure update's own
//! traversal. [`SplatAbsorption::apply_fused`] is that form on the
//! CPU path: a five-plane ring buffer over `p` (halo 2 for the
//! `Λ²` term), emitting each filtered plane in the same pass that
//! streams the grid, with no full-grid filtered copy ever
//! existing. [`SplatAbsorption::apply_unfused`] is kept as the
//! reference the fused form is tested against.
//!
//! **Measured overhead** (`examples/splat_overhead.rs`, this VM,
//! 96³ homogeneous lossy grid, release build, Dec 2026): lossless
//! step 20.3 ms; SPLAT fused step 31.5 ms (**+55.7%**); SPLAT
//! unfused step 67.4 ms (**+232.9%**). Fusion cuts the unfused
//! overhead roughly fourfold, but the paper's ≤ 5% does **not**
//! transfer to this CPU path: the baseline step is leto's
//! SIMD-swept update, against which a scalar ring-buffer filter
//! pass over the full grid is simply expensive. The 5% figure is
//! a fused-GPU property, and SPLAT here refuses the GPU path
//! rather than implying otherwise.
//!
//! # Regime
//!
//! Calibration and its guards live in
//! `kwavers_medium::absorption::splat` (one-octave band, {1, Λ}
//! ceiling at y ≈ 1.70, a₄ refused above a 3.5-ppw band top,
//! automated variant selection). This module adds the solver-side
//! guards: staggered grid, no GPU, no k-space correction, no
//! Yoshida4 (the calibration is per-step-`h`; the composition's
//! sub-steps have different `h`), enforced at solver construction.
//! The pressure modulus stays the lossless `ρ₀c₀²` — unlike the
//! relaxation path there is no unrelaxed modulus, because the loss
//! lives entirely in this filter.

use std::collections::HashMap;

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_medium::absorption::{
    calibrate_splat, SplatCalibrationContext, SplatCoefficients, SplatMaterial, SplatVariant,
};
use kwavers_medium::material_fields::MaterialFields;
use leto::Array3;

/// Mirror reflection of an index about the cell centres (the
/// solver-wide boundary convention for stencil reads).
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

/// SPLAT filter state for one FDTD grid. See the module docs for
/// the state audit.
#[derive(Debug, Clone)]
pub struct SplatAbsorption {
    /// One fitted filter per distinct `(c0, α0, y)` material.
    coefficients: Vec<SplatCoefficients>,
    /// Per-cell index into `coefficients`.
    material_index: Array3<u32>,
    /// The context every coefficient was calibrated under.
    context: SplatCalibrationContext,
    /// Worst in-band relative error across the fitted materials.
    worst_fit_error: f64,
    /// Full-grid scratch allocated lazily only by the unfused reference apply.
    scratch: Option<Array3<f64>>,
}

impl SplatAbsorption {
    /// Calibrate one filter per distinct material on the grid.
    ///
    /// Distinctness is exact on the `(c0, α0, y)` triple: a
    /// homogeneous grid calibrates exactly one filter. Lossless
    /// cells (`α0 = 0`) short-circuit to the identity filter
    /// without a fit. Construction cost scales with the number of
    /// distinct materials, not with the grid.
    ///
    /// # Errors
    /// Propagates the context validation and per-material
    /// calibration guards from
    /// `kwavers_medium::absorption::splat` (one-octave band,
    /// variant ceilings), and rejects non-positive sound speed.
    pub fn new(
        materials: &MaterialFields,
        context: SplatCalibrationContext,
    ) -> KwaversResult<Self> {
        context.validate()?;
        let shape = materials.c0.shape();
        let mut index_of: HashMap<(u64, u64, u64), u32> = HashMap::new();
        let mut coefficients: Vec<SplatCoefficients> = Vec::new();
        let mut material_index = Array3::<u32>::zeros(shape);
        let mut worst_fit_error = 0.0f64;
        for ((idx, &c), (&a0, &y)) in material_index
            .iter_mut()
            .zip(materials.c0.iter())
            .zip(materials.alpha0.iter().zip(materials.alpha_power.iter()))
        {
            if !c.is_finite() || c <= 0.0 {
                return Err(KwaversError::InvalidInput(
                    "SPLAT absorption requires positive sound speed everywhere".to_owned(),
                ));
            }
            let key = (c.to_bits(), a0.to_bits(), y.to_bits());
            // New keys are assigned the next coefficient slot; the
            // calibration itself happens just below, outside the
            // entry closure, so its errors propagate.
            let id = *index_of
                .entry(key)
                .or_insert_with(|| coefficients.len() as u32);
            if id as usize == coefficients.len() {
                let material = SplatMaterial {
                    sound_speed: c,
                    alpha0_np_per_m_at_1mhz: a0,
                    y,
                };
                let coeffs = calibrate_splat(&context, &material, SplatVariant::Auto)?;
                worst_fit_error = worst_fit_error.max(coeffs.worst_in_band_rel_error);
                coefficients.push(coeffs);
            }
            *idx = id;
        }
        Ok(Self {
            coefficients,
            material_index,
            context,
            worst_fit_error,
            scratch: None,
        })
    }

    /// Persistent full-grid `f64` state fields: **zero** (C4). The
    /// material-index grid is `u32` bookkeeping shared with any
    /// heterogeneous-medium path, and the scratch is a work buffer,
    /// not state.
    #[must_use]
    pub fn persistent_field_count(&self) -> usize {
        0
    }

    /// Number of distinct materials calibrated.
    #[must_use]
    pub fn material_count(&self) -> usize {
        self.coefficients.len()
    }

    /// The per-material coefficient sets.
    #[must_use]
    pub fn coefficients(&self) -> &[SplatCoefficients] {
        &self.coefficients
    }

    /// The calibration context.
    #[must_use]
    pub fn context(&self) -> SplatCalibrationContext {
        self.context
    }

    /// Worst in-band relative error across materials.
    #[must_use]
    pub fn worst_fit_error(&self) -> f64 {
        self.worst_fit_error
    }

    /// The diagonal Laplacian `Λ_d`'s operator at one cell:
    /// `Σ_{a<b} (p[x+ê_a+ê_b] + p[x+ê_a−ê_b] + p[x−ê_a+ê_b] +
    /// p[x−ê_a−ê_b] − 4p[x])` over the context dimension's planes.
    fn diagonal_laplacian_at(
        &self,
        p: &[f64],
        shape: [usize; 3],
        i: isize,
        j: isize,
        k: isize,
    ) -> f64 {
        let read = |di: isize, dj: isize, dk: isize| {
            p[(reflect(i + di, shape[0]) * shape[1] + reflect(j + dj, shape[1])) * shape[2]
                + reflect(k + dk, shape[2])]
        };
        let center = read(0, 0, 0);
        let d = self.context.dimension;
        let axes: &[(isize, isize, isize)] = &[(1, 0, 0), (0, 1, 0), (0, 0, 1)];
        let mut acc = 0.0;
        for a in 0..d {
            for b in a + 1..d {
                let (ax, ay, az) = axes[a];
                let (bx, by, bz) = axes[b];
                acc += read(ax + bx, ay + by, az + bz)
                    + read(ax - bx, ay - by, az - bz)
                    + read(-ax + bx, -ay + by, -az + bz)
                    + read(-ax - bx, -ay - by, -az - bz)
                    - 4.0 * center;
            }
        }
        acc
    }

    /// Filter one cell from a source field (flat slices), given the
    /// already-computed `Λp` at the cell and its neighbours along
    /// axis 0 for the `Λ²` term. Used by the unfused reference.
    fn filter_cell_from(
        &self,
        src: &[f64],
        shape: [usize; 3],
        i: usize,
        j: usize,
        k: usize,
        coeffs: &SplatCoefficients,
    ) -> f64 {
        let (i, j, k) = (i as isize, j as isize, k as isize);
        let center = src[(i as usize * shape[1] + j as usize) * shape[2] + k as usize];
        if coeffs.a4 == 0.0 && coeffs.a_d2 == 0.0 && coeffs.a2 == 0.0 {
            return coeffs.a_tilde * center;
        }
        let lp = self.laplacian_direct(src, shape, i, j, k);
        let mut out = coeffs.a_tilde * center + coeffs.a2 * lp;
        if coeffs.a_d2 != 0.0 {
            out += coeffs.a_d2 * self.diagonal_laplacian_at(src, shape, i, j, k);
        }
        if coeffs.a4 != 0.0 {
            // Λ²p at the cell: apply Λ to the Λp field — computed by
            // evaluating Λp at the six neighbours and the centre.
            let lp_c = lp;
            let mut l2 = -2.0 * (self.context.dimension as f64) * lp_c;
            for (di, dj, dk) in [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ] {
                l2 += self.laplacian_direct(src, shape, i + di, j + dj, k + dk);
            }
            // Degenerate axes: laplacian_direct already restricts
            // to the first `dimension` axes, so neighbour reads
            // along a degenerate axis return lp_c; remove them.
            let degenerate = 3 - self.context.dimension;
            l2 -= degenerate as f64 * 2.0 * lp_c;
            out += coeffs.a4 * l2;
        }
        out
    }

    /// `Λp` at one cell, restricted to the context dimension's axes.
    fn laplacian_direct(&self, p: &[f64], shape: [usize; 3], i: isize, j: isize, k: isize) -> f64 {
        let read = |di: isize, dj: isize, dk: isize| {
            p[(reflect(i + di, shape[0]) * shape[1] + reflect(j + dj, shape[1])) * shape[2]
                + reflect(k + dk, shape[2])]
        };
        let center = read(0, 0, 0);
        let d = self.context.dimension;
        let mut acc = -2.0 * (d as f64) * center;
        let offsets: &[(isize, isize, isize)] = &[(1, 0, 0), (0, 1, 0), (0, 0, 1)];
        for &(di, dj, dk) in offsets.iter().take(d) {
            acc += read(di, dj, dk) + read(-di, -dj, -dk);
        }
        acc
    }

    /// Reference apply: copy `p` to the scratch grid, then filter
    /// every cell reading only the copy. This is the unfused form —
    /// a full extra pass over the grid — kept as the fused form's
    /// test oracle and the overhead benchmark's baseline.
    ///
    /// # Panics
    /// Panics if `p` does not have the shape this state was built
    /// for, or is not in standard (contiguous) layout — both are
    /// solver invariants, not runtime conditions.
    pub fn apply_unfused(&mut self, p: &mut Array3<f64>) {
        let shape = [p.shape()[0], p.shape()[1], p.shape()[2]];
        self.scratch
            .get_or_insert_with(|| Array3::zeros(shape))
            .clone_from(p);
        let src = self.scratch.as_ref().unwrap().as_slice().unwrap();
        let idx = self.material_index.as_slice().unwrap();
        let dst = p.as_slice_mut().unwrap();
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let id = (i * shape[1] + j) * shape[2] + k;
                    let coeffs = self.coefficients[idx[id] as usize];
                    dst[id] = self.filter_cell_from(src, shape, i, j, k, &coeffs);
                }
            }
        }
    }

    /// Fused apply: stream `p` plane by plane (axis 0) through a
    /// five-plane ring buffer, computing `Λp` into a three-plane
    /// ring and emitting each filtered plane in the same pass. No
    /// full-grid filtered copy exists at any point; the only
    /// storage beyond `p` is 8 planes. Grids with fewer than 5
    /// planes along axis 0 fall back to the unfused form (the ring
    /// cannot hold its halo there; such grids are not the
    /// performance case).
    ///
    /// # Panics
    /// Panics if `p` does not have the shape this state was built
    /// for, or is not in standard (contiguous) layout — both are
    /// solver invariants, not runtime conditions.
    pub fn apply_fused(&mut self, p: &mut Array3<f64>) {
        let shape = [p.shape()[0], p.shape()[1], p.shape()[2]];
        let [nx, ny, nz] = shape;
        if nx < 5 {
            self.apply_unfused(p);
            return;
        }
        let plane = ny * nz;
        // Borrow the index grid (no per-call copy); the homogeneous
        // fast path skips the per-cell lookup entirely.
        let idx_all = self.material_index.as_slice().unwrap();
        let single = if self.coefficients.len() == 1 {
            Some(self.coefficients[0])
        } else {
            None
        };
        let d = self.context.dimension;
        // Reflected in-plane neighbour indices, computed once per
        // apply rather than per cell.
        let jm_of: Vec<usize> = (0..ny).map(|j| reflect(j as isize - 1, ny)).collect();
        let jp_of: Vec<usize> = (0..ny).map(|j| reflect(j as isize + 1, ny)).collect();
        let km_of: Vec<usize> = (0..nz).map(|k| reflect(k as isize - 1, nz)).collect();
        let kp_of: Vec<usize> = (0..nz).map(|k| reflect(k as isize + 1, nz)).collect();
        // Ring of input planes (slots: plane % 5) and of Λp planes
        // (slots: plane % 3).
        let mut ring_p = vec![0.0f64; 5 * plane];
        let mut ring_l = vec![0.0f64; 3 * plane];
        let ps = p.as_slice_mut().unwrap();

        let load_plane = |ps: &[f64], ring_p: &mut [f64], plane_idx: usize| {
            let slot = (plane_idx % 5) * plane;
            ring_p[slot..slot + plane]
                .copy_from_slice(&ps[plane_idx * plane..(plane_idx + 1) * plane]);
        };
        // Λp for one plane, from the ring (needs planes i−1, i, i+1
        // present in ring_p under their reflected indices).
        let compute_laplane = |ring_p: &[f64], ring_l: &mut [f64], i: usize| {
            let slot_l = (i % 3) * plane;
            let slot_c = (i % 5) * plane;
            let slot_m = (reflect(i as isize - 1, nx) % 5) * plane;
            let slot_p = (reflect(i as isize + 1, nx) % 5) * plane;
            for j in 0..ny {
                let jm = jm_of[j];
                let jp = jp_of[j];
                for k in 0..nz {
                    let center = ring_p[slot_c + j * nz + k];
                    let mut acc = ring_p[slot_m + j * nz + k] + ring_p[slot_p + j * nz + k];
                    acc += ring_p[slot_c + jm * nz + k] + ring_p[slot_c + jp * nz + k];
                    if d == 3 {
                        acc +=
                            ring_p[slot_c + j * nz + km_of[k]] + ring_p[slot_c + j * nz + kp_of[k]];
                    }
                    ring_l[slot_l + j * nz + k] = acc - 2.0 * (d as f64) * center;
                }
            }
        };

        // Prime the ring with planes 0..=2 and Λp planes 0, 1.
        for q in 0..=2 {
            load_plane(ps, &mut ring_p, q);
        }
        compute_laplane(&ring_p, &mut ring_l, 0);
        compute_laplane(&ring_p, &mut ring_l, 1);

        for i in 0..nx {
            // Ensure p planes up to i+2 and Λp plane i+1 exist.
            if i + 2 < nx {
                load_plane(ps, &mut ring_p, i + 2);
            }
            if i + 1 < nx {
                compute_laplane(&ring_p, &mut ring_l, i + 1);
            }
            // Emit filtered plane i.
            let slot_p = (i % 5) * plane;
            let slot_l = (i % 3) * plane;
            let im = reflect(i as isize - 1, nx);
            let ip = reflect(i as isize + 1, nx);
            let slot_lm = (im % 3) * plane;
            let slot_lp = (ip % 3) * plane;
            for j in 0..ny {
                let jm = jm_of[j];
                let jp = jp_of[j];
                for k in 0..nz {
                    let id = i * plane + j * nz + k;
                    let coeffs = match single {
                        Some(c) => c,
                        None => self.coefficients[idx_all[id] as usize],
                    };
                    let center = ring_p[slot_p + j * nz + k];
                    let lp = ring_l[slot_l + j * nz + k];
                    let mut out = coeffs.a_tilde * center + coeffs.a2 * lp;
                    if coeffs.a4 != 0.0 {
                        let mut l2 = -2.0 * (d as f64) * lp;
                        l2 += ring_l[slot_lm + j * nz + k] + ring_l[slot_lp + j * nz + k];
                        l2 += ring_l[slot_l + jm * nz + k] + ring_l[slot_l + jp * nz + k];
                        if d == 3 {
                            l2 += ring_l[slot_l + j * nz + km_of[k]]
                                + ring_l[slot_l + j * nz + kp_of[k]];
                        }
                        out += coeffs.a4 * l2;
                    }
                    if coeffs.a_d2 != 0.0 {
                        // Diagonal Laplacian from ring_p planes
                        // i−1, i, i+1 (all resident).
                        let slot_pm = (im % 5) * plane;
                        let slot_pp = (ip % 5) * plane;
                        let mut ld = ring_p[slot_pp + jp * nz + k]
                            + ring_p[slot_pp + jm * nz + k]
                            + ring_p[slot_pm + jp * nz + k]
                            + ring_p[slot_pm + jm * nz + k]
                            - 4.0 * center;
                        if d == 3 {
                            let km = km_of[k];
                            let kp = kp_of[k];
                            // (x,z) diagonals
                            ld += ring_p[slot_pp + j * nz + kp]
                                + ring_p[slot_pp + j * nz + km]
                                + ring_p[slot_pm + j * nz + kp]
                                + ring_p[slot_pm + j * nz + km]
                                - 4.0 * center;
                            // (y,z) diagonals
                            ld += ring_p[slot_p + jp * nz + kp]
                                + ring_p[slot_p + jp * nz + km]
                                + ring_p[slot_p + jm * nz + kp]
                                + ring_p[slot_p + jm * nz + km]
                                - 4.0 * center;
                        }
                        out += coeffs.a_d2 * ld;
                    }
                    ps[id] = out;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
