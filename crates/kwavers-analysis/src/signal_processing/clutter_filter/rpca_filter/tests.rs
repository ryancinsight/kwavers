//! Regression tests for the RPCA clutter filter and its grouped-angle
//! GA-RPCA wrapper.
//!
//! The fixtures are deterministic (SplitMix64-seeded) low-rank + sparse
//! decompositions with known ground truth, mirroring the tissue/blood
//! structure of Xue et al. (2026): tissue is low-rank and strong, blood is
//! sparse and weaker, and the filter must recover the split without a
//! user-supplied rank threshold.

use super::grouped::{fmas_compound, grouped_power_doppler, GroupedAngleRpcaFilter};
use super::{RpcaConfig, RpcaFilter};
use eunomia::Complex64;
use leto::{Array1, Array2};

/// Deterministic SplitMix64 stream of f64 values in (-1, 1).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // 53-bit mantissa draw mapped to (-1, 1).
        let bits = self.next_u64() >> 11;
        (bits as f64) / (1u64 << 52) as f64 - 1.0
    }

    fn next_complex(&mut self) -> Complex64 {
        Complex64::new(self.next_f64(), self.next_f64())
    }
}

fn frobenius_norm(m: &Array2<Complex64>) -> f64 {
    m.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

fn sub(a: &Array2<Complex64>, b: &Array2<Complex64>) -> Array2<Complex64> {
    let mut out = a.clone();
    for (o, &y) in out.iter_mut().zip(b.iter()) {
        *o -= y;
    }
    out
}

/// Ground-truth fixture: `x = tissue + blood + noise` on a
/// `pixels x frames` Casorati matrix. Tissue is exactly rank `rank`
/// (outer products of spatial fields with slow temporal modulations),
/// blood is nonzero on `blood_fraction` of pixels with temporally
/// decorrelating phase, noise is dense and weak.
struct Fixture {
    x: Array2<Complex64>,
    tissue: Array2<Complex64>,
    blood: Array2<Complex64>,
    blood_mask: Vec<bool>,
}

fn make_fixture(pixels: usize, frames: usize, rank: usize, blood_fraction: f64) -> Fixture {
    let mut rng = SplitMix64(0x2026_1228);
    // Tissue: rank-`rank` with dominant first mode.
    let mut tissue = Array2::<Complex64>::zeros((pixels, frames));
    for r in 0..rank {
        let spatial: Vec<Complex64> = (0..pixels).map(|_| rng.next_complex()).collect();
        let scale = 30.0 / (r as f64 + 1.0);
        for (i, &s) in spatial.iter().enumerate() {
            for t in 0..frames {
                let phase = 2.0 * std::f64::consts::PI * (r as f64) * (t as f64) / (frames as f64);
                tissue[[i, t]] += s * Complex64::new(phase.cos(), phase.sin()) * scale;
            }
        }
    }
    // Blood: sparse support, per-pixel random-walk phase (advecting speckle).
    let mut blood = Array2::<Complex64>::zeros((pixels, frames));
    let mut blood_mask = vec![false; pixels];
    for i in 0..pixels {
        if rng.next_f64().abs() < blood_fraction {
            blood_mask[i] = true;
            let base = rng.next_complex();
            let mut phase = 0.0;
            for t in 0..frames {
                phase += rng.next_f64() * 0.9;
                blood[[i, t]] = base * Complex64::new(phase.cos(), phase.sin());
            }
        }
    }
    // Noise: dense, RMS 0.32.
    let mut x = tissue.clone();
    for i in 0..pixels {
        for t in 0..frames {
            x[[i, t]] += blood[[i, t]] + rng.next_complex() * 0.32;
        }
    }
    Fixture {
        x,
        tissue,
        blood,
        blood_mask,
    }
}

#[test]
fn decomposes_low_rank_plus_sparse_fixture() {
    let fixture = make_fixture(400, 60, 3, 0.05);
    let result = RpcaFilter::new(RpcaConfig::default())
        .expect("default config is valid")
        .decompose(&fixture.x)
        .expect("fixture decomposes");

    assert!(
        result.converged,
        "ADMM must converge on the fixture (residual {})",
        result.relative_residual
    );
    // Reconstruction: C + B reconstructs X to solver tolerance.
    let mut recon = result.low_rank.clone();
    for (r, &s) in recon.iter_mut().zip(result.sparse.iter()) {
        *r += s;
    }
    let rel = frobenius_norm(&sub(&recon, &fixture.x)) / frobenius_norm(&fixture.x);
    assert!(rel < 1e-6, "reconstruction relative error {rel:e}");

    // Separation quality: mean recovered sparse energy per pixel is much
    // higher on the true blood support than off it, and the low-rank part
    // tracks the tissue component. (Prototype calibration at this fixture
    // size: on/off mean ratio ~12, tissue relative error ~0.006; the
    // asserted bounds keep a wide margin.)
    let (mut on, mut on_n) = (0.0, 0usize);
    let (mut off, mut off_n) = (0.0, 0usize);
    for i in 0..fixture.blood_mask.len() {
        let e: f64 = result
            .sparse
            .index_axis::<1>(0, i)
            .expect("row in range")
            .iter()
            .map(|z| z.norm_sqr())
            .sum();
        if fixture.blood_mask[i] {
            on += e;
            on_n += 1;
        } else {
            off += e;
            off_n += 1;
        }
    }
    let (on_mean, off_mean) = (on / on_n as f64, off / off_n as f64);
    assert!(
        on_mean > 4.0 * off_mean,
        "sparse energy must concentrate on blood support (on-mean {on_mean:.3}, off-mean {off_mean:.3})"
    );
    let tissue_err =
        frobenius_norm(&sub(&result.low_rank, &fixture.tissue)) / frobenius_norm(&fixture.tissue);
    assert!(
        tissue_err < 0.25,
        "low-rank part must track tissue (relative error {tissue_err:.3})"
    );
}

#[test]
fn pure_low_rank_input_yields_negligible_sparse_part() {
    let mut rng = SplitMix64(7);
    let (pixels, frames) = (200, 50);
    let spatial: Vec<Complex64> = (0..pixels).map(|_| rng.next_complex() * 10.0).collect();
    let mut x = Array2::<Complex64>::zeros((pixels, frames));
    for i in 0..pixels {
        for t in 0..frames {
            x[[i, t]] = spatial[i];
        }
    }
    let result = RpcaFilter::new(RpcaConfig::default())
        .expect("default config is valid")
        .decompose(&x)
        .expect("rank-one input decomposes");
    assert!(
        frobenius_norm(&result.sparse) < 1e-6 * frobenius_norm(&x),
        "stationary rank-one input is entirely clutter"
    );
}

#[test]
fn pure_sparse_input_yields_negligible_low_rank_part() {
    let fixture = make_fixture(300, 40, 0, 0.05);
    let result = RpcaFilter::new(RpcaConfig::default())
        .expect("default config is valid")
        .decompose(&fixture.blood)
        .expect("sparse input decomposes");
    assert!(
        frobenius_norm(&result.low_rank) < 0.05 * frobenius_norm(&fixture.blood),
        "purely sparse input must not manufacture a low-rank part"
    );
}

#[test]
fn rejects_empty_nonfinite_and_bad_config() {
    let filter = RpcaFilter::new(RpcaConfig::default()).expect("default config is valid");
    let empty = Array2::<Complex64>::zeros((0, 10));
    assert!(filter.decompose(&empty).is_err());
    let mut nan = Array2::<Complex64>::zeros((4, 4));
    nan[[1, 1]] = Complex64::new(f64::NAN, 0.0);
    assert!(filter.decompose(&nan).is_err());
    assert!(RpcaFilter::new(RpcaConfig {
        tolerance: 0.0,
        ..RpcaConfig::default()
    })
    .is_err());
    assert!(RpcaFilter::new(RpcaConfig {
        max_iterations: 0,
        ..RpcaConfig::default()
    })
    .is_err());
}

#[test]
fn default_lambda_is_candes_choice() {
    let fixture = make_fixture(100, 40, 1, 0.05);
    let result = RpcaFilter::new(RpcaConfig::default())
        .expect("default config is valid")
        .decompose(&fixture.x)
        .expect("fixture decomposes");
    let expected = 1.0 / (100f64).sqrt();
    assert!(
        (result.lambda - expected).abs() < 1e-12,
        "default lambda must be 1/sqrt(max(m, n)) (got {}, want {expected})",
        result.lambda
    );
}

#[test]
fn grouped_filter_matches_per_angle_rpca() {
    let angle_a = make_fixture(200, 50, 2, 0.05).x;
    let angle_b = make_fixture(200, 50, 3, 0.08).x;
    let grouped = GroupedAngleRpcaFilter::new(RpcaConfig::default())
        .expect("default config is valid")
        .filter_angles(&[angle_a.clone(), angle_b.clone()])
        .expect("grouped filtering succeeds");
    let single = RpcaFilter::new(RpcaConfig::default()).expect("default config is valid");
    for (got, input) in grouped.iter().zip([&angle_a, &angle_b]) {
        let want = single.filter(input).expect("single-angle filtering succeeds");
        assert_eq!(got, &want, "grouped path must be per-angle RPCA, exactly");
    }
}

#[test]
fn grouped_filter_rejects_mismatched_pixel_counts() {
    let a = Array2::<Complex64>::zeros((100, 20));
    let b = Array2::<Complex64>::zeros((90, 20));
    assert!(
        GroupedAngleRpcaFilter::new(RpcaConfig::default())
            .expect("default config is valid")
            .filter_angles(&[a, b])
            .is_err()
    );
}

#[test]
fn fmas_identical_frames_scale_with_pair_count() {
    // For identical frames f, each pair product is |f|^2 (real, >= 0), whose
    // signed square root is |f|; the FMAS sum is C(N,2) * |f| elementwise.
    let frame = Array1::from_vec(
        3,
        vec![
            Complex64::new(3.0, 4.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, -2.0),
        ],
    )
    .expect("fixture length matches");
    let out = fmas_compound(&[frame.clone(), frame.clone(), frame.clone()])
        .expect("three frames compound");
    for (o, f) in out.iter().zip(frame.iter()) {
        assert!(
            (o.re - 3.0 * f.norm()).abs() < 1e-12 && o.im.abs() < 1e-12,
            "FMAS of 3 identical frames must be 3*|f| (got {o:?})"
        );
    }
}

#[test]
fn fmas_requires_at_least_two_frames() {
    let frame = Array1::from_vec(2, vec![Complex64::new(1.0, 1.0); 2])
        .expect("fixture length matches");
    assert!(fmas_compound(&[frame]).is_err());
    assert!(fmas_compound(&[]).is_err());
}

#[test]
fn grouped_power_doppler_single_angle_is_plain_power() {
    let mut rng = SplitMix64(11);
    let values: Vec<Complex64> = (0..20).map(|_| rng.next_complex()).collect();
    let sparse = Array2::from_shape_vec((5, 4), values).expect("fixture shape matches");
    let pd = grouped_power_doppler(std::slice::from_ref(&sparse))
        .expect("single-angle PD is defined");
    for i in 0..5 {
        let want: f64 = sparse
            .index_axis::<1>(0, i)
            .expect("row in range")
            .iter()
            .map(|z| z.norm_sqr())
            .sum();
        assert!((pd[i] - want).abs() < 1e-9 * want.max(1.0));
    }
}
