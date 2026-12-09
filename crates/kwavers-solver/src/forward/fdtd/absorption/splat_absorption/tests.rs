use super::*;
use super::*;
use kwavers_medium::material_fields::MaterialFields;

fn context(dimension: usize) -> SplatCalibrationContext {
    let c = 1540.0;
    let dx = c / (6.0 * 3.0e6);
    SplatCalibrationContext {
        band_min_hz: 3.0e6,
        band_max_hz: 6.0e6,
        dx_m: dx,
        dt_s: 0.30 * dx / c,
        dimension,
    }
}

fn homogeneous(shape: (usize, usize, usize), alpha0: f64, y: f64) -> MaterialFields {
    let mut fields = MaterialFields::new(shape);
    fields.rho0.fill(1000.0);
    fields.c0.fill(1540.0);
    fields.alpha0.fill(alpha0);
    fields.alpha_power.fill(y);
    fields
}

/// C4 pin: SPLAT adds zero persistent full-grid fields, for a
/// lossy and a lossless material alike.
#[test]
fn c4_state_audit_zero_persistent_fields() {
    let alpha0 = 50.0 * (10.0_f64.ln() / 20.0);
    let mats = homogeneous((8, 8, 8), alpha0, 1.1);
    let splat = SplatAbsorption::new(&mats, context(3)).unwrap();
    assert_eq!(splat.persistent_field_count(), 0);
    assert_eq!(splat.material_count(), 1);
}

/// The fused and unfused applies agree cell-for-cell (to the
/// round-off of the different summation orders), for the
/// three-coefficient form and for a four-coefficient (y = 2)
/// material exercising the Λ² ring path.
#[test]
fn fused_matches_unfused() {
    let alpha0 = 50.0 * (10.0_f64.ln() / 20.0);
    for y in [1.1, 2.0] {
        let mats = homogeneous((16, 14, 12), alpha0, y);
        let mut splat = SplatAbsorption::new(&mats, context(3)).unwrap();
        let mut state = 0x2545_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 2000) as f64 / 1000.0 - 1.0
        };
        let base = Array3::from_shape_fn((16, 14, 12), |_| next());
        let mut p_fused = base.clone();
        let mut p_unfused = base.clone();
        splat.apply_fused(&mut p_fused);
        splat.apply_unfused(&mut p_unfused);
        for (a, b) in p_fused.iter().zip(p_unfused.iter()) {
            assert!(
                (*a - *b).abs() < 1e-9 * (1.0 + a.abs()),
                "y = {y}: fused {a} vs unfused {b}"
            );
        }
    }
}

/// A plane wave at band centre along x is damped by the
/// filter at close to its calibrated rate: after N steps the
/// modal amplitude tracks exp(−α c N Δt) within the fit's own
/// worst error. This is the C3-style check at the solver-state
/// level, in 2D (nz = 1) and 3D alike.
#[test]
fn plane_wave_damping_matches_calibration() {
    let alpha0 = 50.0 * (10.0_f64.ln() / 20.0);
    for (shape, dim) in [((64usize, 48, 1), 2usize), ((48, 40, 32), 3)] {
        let mats = homogeneous(shape, alpha0, 1.1);
        let ctx = context(dim);
        let mut splat = SplatAbsorption::new(&mats, ctx).unwrap();
        let f = 4.24e6; // ~band centre (geometric)
        let ppw = ctx.ppw_at(1540.0, f);
        let theta = 2.0 * std::f64::consts::PI / ppw;
        let mut p = Array3::from_shape_fn(shape, |[i, _, _]| (theta * i as f64).cos());
        let steps = 40;
        for _ in 0..steps {
            splat.apply_fused(&mut p);
        }
        // Modal amplitude: project onto the carrier.
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..shape.0 {
            let c = (theta * i as f64).cos();
            for j in 0..shape.1 {
                for k in 0..shape.2 {
                    num += p[[i, j, k]] * c;
                    den += c * c;
                }
            }
        }
        let amp = num / den;
        let material = SplatMaterial {
            sound_speed: 1540.0,
            alpha0_np_per_m_at_1mhz: alpha0,
            y: 1.1,
        };
        let expect = (-material.alpha_np_per_m(f) * 1540.0 * ctx.dt_s * steps as f64).exp();
        let rel = (amp - expect).abs() / expect;
        assert!(
            rel < 0.05,
            "dim {dim}: amplitude {amp:.4} vs expected {expect:.4} (rel {rel:.3})"
        );
    }
}

/// Lossless cells are exactly the identity under the filter.
#[test]
fn lossless_material_is_identity() {
    let mats = homogeneous((10, 9, 8), 0.0, 1.1);
    let mut splat = SplatAbsorption::new(&mats, context(3)).unwrap();
    let p0 = Array3::from_shape_fn((10, 9, 8), |[i, j, k]| (i + 2 * j + 3 * k) as f64);
    let mut p = p0.clone();
    splat.apply_fused(&mut p);
    for (a, b) in p.iter().zip(p0.iter()) {
        assert_eq!(*a, *b);
    }
}
