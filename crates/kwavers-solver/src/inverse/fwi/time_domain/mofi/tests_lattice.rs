//! The FFD lattice smoothness folded onto the kwavers-math grid graph
//! (kwavers#1876 item 4) gives the previous penalty and gradient.

use super::{smoothness, FfdBasis, FfdField};
use kwavers_math::inverse_problems::GridGraph;

/// The pre-fold lattice penalty `λ Σ (u_a − u_b)²` and its gradient.
fn previous(field: &FfdField, weight: f64) -> (f64, Vec<f64>, Vec<f64>) {
    let (ncx, ncy) = (field.n_ctrl_x, field.n_ctrl_y);
    let mut r = 0.0;
    let mut g_ux = vec![0.0; field.len()];
    let mut g_uy = vec![0.0; field.len()];
    let idx = |p: usize, q: usize| q * ncx + p;
    let mut accumulate = |a: usize, b: usize| {
        let dux = field.ux[a] - field.ux[b];
        let duy = field.uy[a] - field.uy[b];
        r += weight * (dux * dux + duy * duy);
        g_ux[a] += 2.0 * weight * dux;
        g_ux[b] -= 2.0 * weight * dux;
        g_uy[a] += 2.0 * weight * duy;
        g_uy[b] -= 2.0 * weight * duy;
    };
    for q in 0..ncy {
        for p in 0..ncx {
            if p + 1 < ncx {
                accumulate(idx(p, q), idx(p + 1, q));
            }
            if q + 1 < ncy {
                accumulate(idx(p, q), idx(p, q + 1));
            }
        }
    }
    (r, g_ux, g_uy)
}

#[test]
fn lattice_smoothness_matches_the_previous_penalty() {
    let (ncx, ncy) = (5, 4);
    let mut field = FfdField::zeros(ncx, ncy, FfdBasis::Bilinear);
    for c in 0..field.len() {
        field.ux[c] = ((c * 7) % 5) as f64 * 1e-4 - 2e-4;
        field.uy[c] = ((c * 3) % 7) as f64 * 5e-5;
    }
    let lattice = GridGraph::unit([ncy, ncx]).unwrap();
    let lambda = 3.7e5;
    let (r, g_ux, g_uy) = smoothness(&lattice, &field, lambda);
    let (r0, g_ux0, g_uy0) = previous(&field, lambda);
    assert!((r - r0).abs() <= 1e-14 * r0.abs(), "{r} vs {r0}");
    for (got, want) in g_ux.iter().chain(&g_uy).zip(g_ux0.iter().chain(&g_uy0)) {
        assert!(
            (got - want).abs() <= 1e-14 * (1.0 + want.abs()),
            "{got} vs {want}"
        );
    }
}
