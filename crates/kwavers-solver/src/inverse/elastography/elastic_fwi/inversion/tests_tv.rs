//! Total-variation regularizer of the elastic FWI over every axis (#1459).
//!
//! The penalty is the smoothed isotropic TV of Rudin, Osher & Fatemi (1992,
//! Physica D 60, eq. 2.1), `Σ_c √(|D⁺μ|²_c + ε)` over **all** voxels with
//! forward differences along x, y and z, divided by the grid spacing for a
//! physical weight (Pa/m, kwavers#1876) and per cell for a per-cell one; the
//! 2-D plane-strain case is `nz = 1`, where the z-differences vanish.

use super::{ElasticFwi, TV_EPSILON};
use crate::forward::elastic::swe::{ElasticPointForce, ElasticWaveConfig};
use crate::inverse::elastography::elastic_fwi::ElasticFwiConfig;
use kwavers_grid::Grid;
use kwavers_math::inverse_problems::RegularizationWeight;
use kwavers_medium::homogeneous::HomogeneousMedium;
use leto::Array3;

const MU_BG: f64 = 4000.0;
/// Grid spacing of [`tv_only`] \[m\].
const H: f64 = 1.0e-3;

/// A tiny FWI engine whose only active term is `λ_TV = 1` physical TV.
fn tv_only(shape: [usize; 3]) -> ElasticFwi {
    tv_engine(shape, [H; 3], RegularizationWeight::Physical(1.0))
}

/// A tiny FWI engine on `spacing` whose only active term is `tv` TV.
fn tv_engine(shape: [usize; 3], spacing: [f64; 3], tv: RegularizationWeight) -> ElasticFwi {
    let [nx, ny, nz] = shape;
    let g = Grid::new(nx, ny, nz, spacing[0], spacing[1], spacing[2]).expect("grid");
    let m = HomogeneousMedium::elastic_homogeneous(1000.0, 3.464_101_6, 2.0, &g).expect("medium");
    let swe = || ElasticWaveConfig {
        time_step: 0.0,
        save_every: 1,
        pml_thickness: 1,
        ..ElasticWaveConfig::default()
    };
    let n_steps = 2;
    let source = vec![ElasticPointForce::zeros((1, 1, 0), n_steps)];
    let mut cfg = ElasticFwiConfig::new(n_steps, 1.0e-7, vec![(2, 2, 0)], source);
    cfg.tv_weight = tv;
    let mu0 = Array3::from_elem(g.dimensions(), MU_BG);
    let observed = ElasticFwi::synthesize_observed(&g, swe(), &m, &mu0, &cfg).expect("observed");
    ElasticFwi::new(&g, swe(), &m, mu0, observed, cfg).expect("fwi")
}

/// Deterministic ±`amplitude` pattern (an LCG; no RNG dependency).
fn noise(index: usize, amplitude: f64) -> f64 {
    let mixed = (index as u64 ^ 0x9e37_79b9_7f4a_7c15).wrapping_mul(6_364_136_223_846_793_005);
    amplitude * (2.0 * ((mixed >> 11) as f64 / (1_u64 << 53) as f64) - 1.0)
}

/// #1459 reproduction: noise on the slices `k ≥ 1` must cost TV. Before the
/// fix the penalty only differenced the `k = 0` plane, so 7 of 8 slices of
/// 300 Pa noise added nothing.
#[test]
fn tv_penalty_charges_noise_on_every_slice() {
    let shape = [10, 10, 8];
    let fwi = tv_only(shape);
    let smooth = Array3::from_elem(shape, MU_BG);
    let mut noisy = smooth.clone();
    for (n, ([_, _, k], value)) in noisy.indexed_iter_mut().expect("owned").enumerate() {
        if k >= 1 {
            *value += noise(n, 300.0);
        }
    }
    let flat = fwi.regularization_penalty(&smooth);
    let rough = fwi.regularization_penalty(&noisy);
    // 10·10·7 noisy voxels with O(300 Pa) differences: far above 1e3.
    assert!(
        rough - flat > 1.0e4,
        "noise on k ≥ 1 must be penalized: TV(smooth) = {flat}, TV(noisy) = {rough}"
    );
}

/// The z-differences count, also for a model that varies only along z.
#[test]
fn tv_penalty_includes_z_differences() {
    let shape = [4, 5, 6];
    let fwi = tv_only(shape);
    let ramp = Array3::from_shape_fn(shape, |[_, _, k]| MU_BG + 100.0 * k as f64);
    // Every voxel below the last z-plane has |D⁺μ| = 100 Pa per cell, i.e.
    // 100/H Pa/m; the last plane has no forward difference (Neumann), so √ε.
    let eps = TV_EPSILON.sqrt();
    let expected = 4.0 * 5.0 * (5.0 * (100.0 / H).hypot(eps) + eps);
    let actual = fwi.regularization_penalty(&ramp);
    assert!(
        (actual - expected).abs() <= 1e-9 * expected,
        "z-ramp TV = {actual}, expected {expected}"
    );
}

/// The analytic TV gradient matches central differences of the penalty on
/// every slice, including the z-coupling terms.
#[test]
fn tv_gradient_matches_finite_difference_on_every_slice() {
    let shape = [5, 4, 4];
    let fwi = tv_only(shape);
    let mu = Array3::from_shape_fn(shape, |[i, j, k]| {
        MU_BG + noise(i * 16 + j * 4 + k, 200.0) + 30.0 * k as f64
    });
    let mut grad = Array3::zeros(shape);
    fwi.add_regularization_gradient(&mut grad, &mu);
    let h = 1.0e-3;
    for index in [[0, 0, 0], [2, 1, 1], [3, 2, 2], [4, 3, 3], [1, 3, 2]] {
        let mut plus = mu.clone();
        let mut minus = mu.clone();
        plus[index] += h;
        minus[index] -= h;
        let fd =
            (fwi.regularization_penalty(&plus) - fwi.regularization_penalty(&minus)) / (2.0 * h);
        assert!(
            (grad[index] - fd).abs() <= 1e-6 * fd.abs().max(1.0),
            "∂TV/∂μ{index:?}: analytic {} vs finite difference {fd}",
            grad[index]
        );
    }
    let off_plane = grad.iter().skip(1).filter(|g| g.abs() > 0.0).count();
    assert!(off_plane > 60, "the gradient must reach every slice");
}

/// Plane strain (`nz = 1`) keeps the 2-D functional exactly.
#[test]
fn tv_penalty_plane_strain_is_the_planar_functional() {
    let shape = [6, 5, 1];
    let fwi = tv_only(shape);
    let mu = Array3::from_shape_fn(shape, |[i, j, _]| MU_BG + noise(i * 5 + j, 250.0));
    let mut expected = 0.0;
    for i in 0..6 {
        for j in 0..5 {
            let dx = if i + 1 < 6 {
                (mu[[i + 1, j, 0]] - mu[[i, j, 0]]) / H
            } else {
                0.0
            };
            let dy = if j + 1 < 5 {
                (mu[[i, j + 1, 0]] - mu[[i, j, 0]]) / H
            } else {
                0.0
            };
            expected += (dx * dx + dy * dy + TV_EPSILON).sqrt();
        }
    }
    let actual = fwi.regularization_penalty(&mu);
    assert!(
        (actual - expected).abs() <= 1e-12 * expected,
        "{actual} vs {expected}"
    );
}

/// A per-cell weight keeps the pre-#1876 per-cell TV on any grid: on an
/// anisotropic one the penalty of a z-ramp is the per-cell value, `100` Pa
/// per cell whatever `dz` is.
#[test]
fn per_cell_tv_weight_ignores_the_spacing() {
    let shape = [4, 5, 6];
    let fwi = tv_engine(
        shape,
        [1e-3, 2e-3, 5e-4],
        RegularizationWeight::PerCell(1.0),
    );
    let ramp = Array3::from_shape_fn(shape, |[_, _, k]| MU_BG + 100.0 * k as f64);
    let eps = TV_EPSILON.sqrt();
    let expected = 4.0 * 5.0 * (5.0 * 100.0_f64.hypot(eps) + eps);
    let actual = fwi.regularization_penalty(&ramp);
    assert!(
        (actual - expected).abs() <= 1e-12 * expected,
        "per-cell TV {actual} vs {expected}"
    );
}
