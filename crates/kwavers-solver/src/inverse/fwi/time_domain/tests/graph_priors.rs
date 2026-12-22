//! The FWI TV, four-direction TV and smoothness priors on the shared
//! kwavers-math grid graph (kwavers#1926, #1876 item 2): frozen masks for
//! every prior, physical spacing, the folded FDTV operator, and per-cell
//! defaults that reproduce the pre-#1876 priors on any grid.

use super::super::gradient::TV_EPSILON;
use super::super::prior_graphs::regularization_graph;
use super::super::FwiProcessor;
use crate::inverse::seismic::parameters::{
    FwiParameters, RegularizationParameters, RegularizationWeight,
};
use kwavers_math::inverse_problems::{add_tv_gradient, tv_energy};
use leto::Array3;

use RegularizationWeight::{PerCell, Physical};

const OFF: RegularizationWeight = RegularizationWeight::OFF;

fn processor(
    tv: RegularizationWeight,
    dtv: RegularizationWeight,
    smoothness: RegularizationWeight,
) -> FwiProcessor {
    FwiProcessor::new(FwiParameters {
        regularization: RegularizationParameters {
            tikhonov_weight: 0.0,
            tv_weight: tv,
            directional_tv_weight: dtv,
            directional_tv_adaptive: false,
            smoothness_weight: smoothness,
        },
        ..FwiParameters::default()
    })
}

fn regularize(
    processor: &FwiProcessor,
    model: &Array3<f64>,
    frozen: Option<&Array3<bool>>,
    spacing: [f64; 3],
) -> Array3<f64> {
    let zero = Array3::zeros(model.shape());
    match processor.apply_regularization(&zero, model, 1.0, frozen, spacing) {
        Ok(gradient) => gradient,
        Err(e) => panic!("regularization failed: {e}"),
    }
}

/// Smooth, non-separable test model with structure along every direction.
fn structured_model(shape: (usize, usize, usize)) -> Array3<f64> {
    Array3::from_shape_fn(shape, |[i, j, k]| {
        let (a, b, c) = (i as f64 * 0.7, j as f64 * 0.5, k as f64 * 0.3);
        1500.0 + 20.0 * (a.sin() + (b + 0.2 * a).cos() + 0.5 * (c - 0.1 * b).sin())
    })
}

/// The pre-fold FWI directional TV (`gradient.rs` before kwavers#1926),
/// kept as the reference the folded graph operator must reproduce.
mod previous {
    use leto::Array3;

    pub const AXIS: [([isize; 3], f64); 3] = [([1, 0, 0], 1.0), ([0, 1, 0], 1.0), ([0, 0, 1], 1.0)];
    pub const FDTV: [([isize; 3], f64); 9] = [
        ([1, 0, 0], 1.0),
        ([0, 1, 0], 1.0),
        ([0, 0, 1], 1.0),
        ([1, 1, 0], 0.5),
        ([1, -1, 0], 0.5),
        ([1, 0, 1], 0.5),
        ([1, 0, -1], 0.5),
        ([0, 1, 1], 0.5),
        ([0, 1, -1], 0.5),
    ];

    fn shifted(p: [usize; 3], offset: [isize; 3], dims: [usize; 3]) -> Option<[usize; 3]> {
        let mut out = [0; 3];
        for axis in 0..3 {
            let v = p[axis] as isize + offset[axis];
            if v < 0 || v >= dims[axis] as isize {
                return None;
            }
            out[axis] = v as usize;
        }
        Some(out)
    }

    pub fn gradient(model: &Array3<f64>, directions: &[([isize; 3], f64)]) -> Array3<f64> {
        let dims = model.shape();
        let w = Array3::from_shape_fn(dims, |p| {
            let mut acc = super::TV_EPSILON;
            for &(offset, a) in directions {
                if let Some(q) = shifted(p, offset, dims) {
                    let d = model[q] - model[p];
                    acc += a * d * d;
                }
            }
            acc.sqrt()
        });
        Array3::from_shape_fn(dims, |p| {
            let mut g = 0.0;
            for &(offset, a) in directions {
                if let Some(q) = shifted(p, offset, dims) {
                    g -= a * (model[q] - model[p]) / w[p];
                }
                if let Some(r) = shifted(p, offset.map(|o| -o), dims) {
                    g += a * (model[p] - model[r]) / w[r];
                }
            }
            g
        })
    }
}

/// At unit spacing and without a mask the folded TV and FDTV priors give
/// the previous FWI operator's gradient (scatter vs gather order only).
#[test]
fn folded_tv_and_fdtv_match_the_previous_operator() {
    let model = structured_model((6, 5, 4));
    for (tv, dtv, reference) in [
        (
            PerCell(1.0),
            OFF,
            previous::gradient(&model, &previous::AXIS),
        ),
        (
            OFF,
            PerCell(1.0),
            previous::gradient(&model, &previous::FDTV),
        ),
    ] {
        let folded = regularize(&processor(tv, dtv, OFF), &model, None, [1.0; 3]);
        for (index, &want) in reference.indexed_iter() {
            let got = folded[index];
            assert!(
                (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "{index:?}: {got} vs {want}"
            );
        }
    }
}

/// A uniform brain inside a 2900 m/s skull: every prior used to pull the
/// brain voxels beside the shell toward skull speed (TV and FDTV ignored
/// the mask, kwavers#1926); now no prior touches a uniform brain.
#[test]
fn masked_tv_priors_do_not_couple_brain_to_skull() {
    let shape = (8, 1, 8);
    let shell = |i: usize, k: usize| i == 0 || k == 0 || i == 7 || k == 7;
    let model = Array3::from_shape_fn(shape, |[i, _, k]| if shell(i, k) { 2900.0 } else { 1500.0 });
    let frozen = Array3::from_shape_fn(shape, |[i, _, k]| shell(i, k));
    let spacing = [5e-4; 3];
    let unmasked_axis = previous::gradient(&model, &previous::AXIS);
    assert!(
        unmasked_axis[[1, 0, 3]].abs() > 0.1,
        "the previous TV coupled across the shell"
    );
    for (tv, dtv) in [(Physical(1.0), OFF), (OFF, Physical(1.0))] {
        let p = processor(tv, dtv, OFF);
        let unmasked = regularize(&p, &model, None, spacing);
        assert!(unmasked[[1, 0, 3]].abs() > 0.1);
        let masked = regularize(&p, &model, Some(&frozen), spacing);
        assert!(
            masked.iter().all(|g| *g == 0.0),
            "tv {tv:?} dtv {dtv:?}: masked prior coupled"
        );
    }
}

/// Physical spacing: on `c = a·x² + b·z²` the smoothness gradient is
/// `−∇²c = −2(a + b)` at every interior voxel for any dx, dz, where per-cell
/// differences gave `−2(a·dx² + b·dz²)` (kwavers#1876 item 2).
#[test]
fn smoothness_prior_is_physical_and_isotropic() {
    let (a, b) = (4.0e6, 1.0e6);
    let p = processor(OFF, OFF, Physical(1.0));
    for (dx, dz) in [(5e-4, 5e-4), (2.5e-4, 2.5e-4), (5e-4, 1.25e-4)] {
        let model = Array3::from_shape_fn((9, 1, 9), |[i, _, k]| {
            1500.0 + a * (i as f64 * dx).powi(2) + b * (k as f64 * dz).powi(2)
        });
        let gradient = regularize(&p, &model, None, [dx, 1e-3, dz]);
        for i in 1..8 {
            for k in 1..8 {
                let g = gradient[[i, 0, k]];
                assert!(
                    (g + 2.0 * (a + b)).abs() < 1e-6 * (a + b),
                    "dx {dx} dz {dz}: {g}"
                );
            }
        }
    }
}

/// The masked FDTV gradient is the exact derivative of its energy on the
/// physically scaled graph.
#[test]
fn masked_fdtv_gradient_matches_finite_difference() {
    let model = structured_model((5, 4, 5));
    let frozen = Array3::from_shape_fn((5, 4, 5), |[i, j, _]| i == 2 && j < 2);
    let graph = match regularization_graph(model.shape(), [1e-3, 2e-3, 5e-4], Some(&frozen))
        .and_then(|graph| graph.with_face_diagonals())
    {
        Ok(graph) => graph,
        Err(e) => panic!("graph: {e}"),
    };
    let epsilon = 1e2;
    let mut analytic = Array3::zeros(model.shape());
    add_tv_gradient(&graph, analytic.view_mut(), model.view(), 1.0, epsilon);
    let h = 1e-5;
    for (index, &g) in analytic.indexed_iter() {
        let mut plus = model.clone();
        let mut minus = model.clone();
        plus[index] += h;
        minus[index] -= h;
        let fd = (tv_energy(&graph, plus.view(), epsilon)
            - tv_energy(&graph, minus.view(), epsilon))
            / (2.0 * h);
        assert!(
            (g - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
            "{index:?}: {g} vs {fd}"
        );
        if frozen[index] {
            assert_eq!(g, 0.0);
        }
    }
}

/// The per-cell smoothness gradient `L·m` of the pre-#1876 FWI: the unit
/// graph Laplacian with Neumann edges, written out independently.
fn per_cell_laplacian(model: &Array3<f64>) -> Array3<f64> {
    let [nx, ny, nz] = model.shape();
    Array3::from_shape_fn(model.shape(), |[i, j, k]| {
        let c = model[[i, j, k]];
        let mut g = 0.0;
        for (inside, q) in [
            (i > 0, [i.wrapping_sub(1), j, k]),
            (i + 1 < nx, [i + 1, j, k]),
            (j > 0, [i, j.wrapping_sub(1), k]),
            (j + 1 < ny, [i, j + 1, k]),
            (k > 0, [i, j, k.wrapping_sub(1)]),
            (k + 1 < nz, [i, j, k + 1]),
        ] {
            if inside {
                g += c - model[q];
            }
        }
        g
    })
}

/// kwavers#1926: the default weights are per cell, so on a non-unit,
/// anisotropic grid the default gradient is `1e-4·∇TV + 1e-2·L·m`. An
/// explicit zero-reference penalty recovers the pre-#1976 formula.
/// Before #1926 the defaults were read as physical, and on this 0.5 mm
/// grid the smoothness term was up to `1/dz² = 1.6e7` times stronger.
#[test]
fn default_priors_reproduce_the_per_cell_regularization_on_any_grid() {
    let model = structured_model((6, 5, 7));
    let defaults = FwiProcessor::new(FwiParameters::default());
    let spacing = [5e-4, 1e-3, 2.5e-4];
    let got = regularize(&defaults, &model, None, spacing);
    let mut legacy = FwiParameters::default();
    legacy.regularization.tikhonov_weight = 1e-3;
    let explicit = regularize(&FwiProcessor::new(legacy), &model, None, spacing);
    let tv = previous::gradient(&model, &previous::AXIS);
    let laplacian = per_cell_laplacian(&model);
    for (index, &g) in got.indexed_iter() {
        let want = 1e-4 * tv[index] + 1e-2 * laplacian[index];
        let old = 1e-3 * model[index] + want;
        assert!((explicit[index] - old).abs() <= 1e-12 * (1.0 + old.abs()));
        assert!(
            (g - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "{index:?}: {g} vs {want}"
        );
    }
    let physical = FwiProcessor::new(FwiParameters {
        regularization: RegularizationParameters {
            tv_weight: Physical(1e-4),
            smoothness_weight: Physical(1e-2),
            ..RegularizationParameters::default()
        },
        ..FwiParameters::default()
    });
    let stronger = regularize(&physical, &model, None, spacing);
    let interior = [2, 2, 3];
    assert!(
        stronger[interior].abs() > 1e6 * got[interior].abs(),
        "the same numbers as physical weights act per metre"
    );
}

/// An explicit physical TV weight acts per metre: on an isotropic grid of
/// spacing `h`, `Physical(w)` is `PerCell(w/h)` (TV smoothing `ε` aside), so
/// halving the spacing doubles the TV gradient of the same model.
#[test]
fn physical_tv_weight_is_per_metre() {
    let model = structured_model((6, 5, 4));
    let per_cell = regularize(&processor(PerCell(1.0), OFF, OFF), &model, None, [1.0; 3]);
    for h in [1e-3, 5e-4] {
        for (tv, dtv) in [(Physical(1.0), OFF), (OFF, Physical(1.0))] {
            let reference = if dtv.is_active() {
                previous::gradient(&model, &previous::FDTV)
            } else {
                per_cell.clone()
            };
            let got = regularize(&processor(tv, dtv, OFF), &model, None, [h; 3]);
            for (index, &g) in got.indexed_iter() {
                let want = reference[index] / h;
                assert!(
                    (g - want).abs() <= 1e-9 * (1.0 + want.abs()),
                    "h {h}, {index:?}: {g} vs {want}"
                );
            }
        }
    }
}

/// The processor builds its prior graphs once per grid and mask and reuses
/// them (kwavers#1940 review): a run of calls that changes the mask, the
/// spacing, the shape and the units in turn, and comes back, gives exactly
/// what a fresh processor gives for each call, so a cached graph never
/// outlives the grid it was built for.
#[test]
fn cached_prior_graphs_follow_the_grid_mask_and_units() {
    let weights = [
        (PerCell(0.3), PerCell(0.2), PerCell(0.1)),
        (Physical(3e-4), Physical(2e-4), OFF),
        (OFF, PerCell(0.2), Physical(1e-7)),
    ];
    let small = structured_model((6, 5, 4));
    let large = structured_model((7, 5, 4));
    let shell = Array3::from_shape_fn([6, 5, 4], |[i, j, _]| i == 2 || j == 4);
    let other = Array3::from_shape_fn([6, 5, 4], |[i, _, k]| i == 3 && k > 0);
    let calls = [
        (&small, None, [1e-3; 3]),
        (&small, Some(&shell), [1e-3; 3]),
        (&small, Some(&other), [1e-3; 3]),
        (&small, Some(&other), [1e-3, 5e-4, 2e-3]),
        (&large, None, [1e-3, 5e-4, 2e-3]),
        (&small, Some(&shell), [1e-3; 3]),
        (&small, Some(&shell), [1e-3; 3]),
    ];
    for (tv, dtv, smoothness) in weights {
        let cached = processor(tv, dtv, smoothness);
        for (model, frozen, spacing) in calls {
            let fresh = processor(tv, dtv, smoothness);
            assert_eq!(
                regularize(&cached, model, frozen, spacing),
                regularize(&fresh, model, frozen, spacing),
                "{tv:?} {dtv:?} {smoothness:?} {spacing:?} masked: {}",
                frozen.is_some()
            );
        }
    }
}
