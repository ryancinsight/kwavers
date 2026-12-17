//! End-cell regression tests for the coupling interpolators (#1417).

use super::super::{HybridInterpolationScheme, InterpolationManager};
use leto::Array3;

const N: usize = 8;

/// Row-major (k fastest) sample coordinates of an `N³` unit-spaced grid,
/// optionally shifted by `offset` along x.
fn coords(offset: f64) -> Vec<(f64, f64, f64)> {
    let mut points = Vec::with_capacity(N * N * N);
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                points.push((i as f64 + offset, j as f64, k as f64));
            }
        }
    }
    points
}

fn field(f: impl Fn(f64, f64, f64) -> f64) -> Array3<f64> {
    let mut a = Array3::zeros((N, N, N));
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                a[[i, j, k]] = f(i as f64, j as f64, k as f64);
            }
        }
    }
    a
}

fn transfer(
    scheme: HybridInterpolationScheme,
    source: &Array3<f64>,
    targets: &[(f64, f64, f64)],
) -> Array3<f64> {
    InterpolationManager::new(scheme)
        .interpolate(source, &coords(0.0), targets)
        .unwrap()
}

#[test]
fn identity_transfer_is_exact_on_every_plane() {
    // Before #1417 the cubic target index was clamped to [1, n − 3] (planes
    // 0, n − 2 and n − 1 were replaced by interior values) and the linear one
    // to n − 2 (plane n − 1 returned plane n − 2).
    let source = field(|x, y, z| (0.7 * x).sin() + (0.3 * y).cos() * z - 0.1 * x * z);
    for scheme in [
        HybridInterpolationScheme::CubicSpline,
        HybridInterpolationScheme::Linear,
    ] {
        let result = transfer(scheme, &source, &coords(0.0));
        for (idx, value) in result.indexed_iter() {
            assert!(
                (value - source[idx]).abs() < 1e-12,
                "{scheme:?} identity broken at {idx:?}: {value} vs {}",
                source[idx]
            );
        }
    }
}

#[test]
fn cubic_reproduces_quadratic_field_in_end_cells() {
    // Keys' boundary samples are exact for quadratics, so the first and last
    // cells (where the 4-point stencil leaves the array) stay exact. The
    // half-cell targets x = i + 0.5 cover both end cells; the last target
    // x = 7.5 lies outside the source and clamps to the last plane.
    let f = |x: f64, y: f64, _z: f64| 0.25 * x * x - 2.0 * x + y;
    let source = field(f);
    let result = transfer(
        HybridInterpolationScheme::CubicSpline,
        &source,
        &coords(0.5),
    );
    for (idx, value) in result.indexed_iter() {
        let [i, j, k] = idx;
        let x = (i as f64 + 0.5).min((N - 1) as f64);
        let expected = f(x, j as f64, k as f64);
        assert!(
            (value - expected).abs() < 1e-12,
            "end-cell cubic error at {idx:?}: {value} vs {expected}"
        );
    }
}
