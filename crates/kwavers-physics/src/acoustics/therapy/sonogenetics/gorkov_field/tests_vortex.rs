use super::*;

/// (c) The steered-vortex audit's saved focal plane (case B:
/// m = 1 vortex steered to (4, 0, 30) mm; located core
/// (4.00, 0.10) mm, ring radius 1.63 mm). The plane is embedded as
/// a z-invariant slab; the velocity mean-square field is derived
/// from the pressure phasor by the linearised Euler relation
/// `V = ∇P/(iωρ)` in-plane (the audit saved pressure only). The
/// force on a positive-contrast Rayleigh particle must point
/// toward the core inside the ring, and the located equilibrium
/// must sit at the core.
#[test]
fn steered_vortex_plane_force_points_to_core() {
    // Fixture: the audit's saved plane, copied into the repository
    // (crates/kwavers-physics/tests/fixtures/) so the suite is
    // self-contained; provenance in the module comment above.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/steered_vortex_caseB_plane_focal.csv"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        panic!("steered-vortex fixture plane required for this validation: {e}")
    });
    let n = 140;
    let dx_mm = 0.3;
    let mut amp = vec![vec![0.0_f64; n]; n];
    let mut phasor = vec![vec![Complex64::new(0.0, 0.0); n]; n];
    for line in text.lines().skip(1) {
        let fields: Vec<f64> = line.split(',').map(|s| s.trim().parse().unwrap()).collect();
        let ix = ((fields[0] + 21.0) / dx_mm).round() as usize;
        let iy = ((fields[1] + 21.0) / dx_mm).round() as usize;
        amp[ix][iy] = fields[2];
        let phase = fields[3].to_radians();
        phasor[ix][iy] = Complex64::new(fields[2] * phase.cos(), fields[2] * phase.sin());
    }
    let h = dx_mm * 1e-3;
    let omega = 2.0 * PI * F0;
    let mut p_sq = Array3::<f64>::zeros([n, n, 3]);
    let mut v_sq = Array3::<f64>::zeros([n, n, 3]);
    let grad = |ix: usize, iy: usize, axis: usize| -> Complex64 {
        // Central difference of the phasor along one in-plane axis.
        let (lo, hi) = match axis {
            0 => (
                phasor[ix.saturating_sub(1)][iy],
                phasor[(ix + 1).min(n - 1)][iy],
            ),
            _ => (
                phasor[ix][iy.saturating_sub(1)],
                phasor[ix][(iy + 1).min(n - 1)],
            ),
        };
        let span =
            if (axis == 0 && (ix == 0 || ix == n - 1)) || (axis == 1 && (iy == 0 || iy == n - 1)) {
                h
            } else {
                2.0 * h
            };
        (hi - lo) / span
    };
    for ix in 0..n {
        for iy in 0..n {
            let gx = grad(ix, iy, 0);
            let gy = grad(ix, iy, 1);
            let v2 = (gx.norm_sqr() + gy.norm_sqr()) / (2.0 * omega * omega * RHO * RHO);
            for iz in 0..3 {
                p_sq[[ix, iy, iz]] = 0.5 * amp[ix][iy] * amp[ix][iy];
                v_sq[[ix, iy, iz]] = v2;
            }
        }
    }
    let field =
        GorkovField::from_mean_square_fields(positive_particle(), water(), &p_sq, &v_sq, [h, h, h])
            .unwrap();

    // Located core from the audit (CSV coordinates, mm).
    let core_mm = (4.00, 0.10);
    let to_mm = |idx: usize| -21.0 + idx as f64 * dx_mm;

    // The global potential minimum on the mid-plane sits at the core
    // (tolerance: two voxels = 0.6 mm; the audit located the core
    // itself on the same grid).
    let u = field.potential();
    let (mut best, mut best_u) = ((0, 0), f64::INFINITY);
    for ix in 0..n {
        for iy in 0..n {
            if u[[ix, iy, 1]] < best_u {
                best_u = u[[ix, iy, 1]];
                best = (ix, iy);
            }
        }
    }
    let (min_x, min_y) = (to_mm(best.0), to_mm(best.1));
    assert!(
        (min_x - core_mm.0).abs() <= 0.61 && (min_y - core_mm.1).abs() <= 0.61,
        "potential minimum at ({min_x}, {min_y}) mm, core at {core_mm:?}"
    );

    // The best located equilibrium agrees.
    let equilibria = field.equilibria();
    assert!(!equilibria.is_empty());
    let eq = equilibria[0];
    // position_m is measured from the grid origin (the CSV plane's
    // -21 mm corner).
    let eq_mm = (eq.position_m[0] * 1e3 - 21.0, eq.position_m[1] * 1e3 - 21.0);
    assert!(
        (eq_mm.0 - core_mm.0).abs() <= 0.61 && (eq_mm.1 - core_mm.1).abs() <= 0.61,
        "equilibrium at {eq_mm:?} mm, core at {core_mm:?}"
    );

    // Inward force on a ring of radius 1.0 mm around the core
    // (inside the 1.63 mm ring): the radial component must point
    // inward at a clear majority of azimuths, with positive mean.
    let fx = &field.force()[0];
    let fy = &field.force()[1];
    let mut inward = 0;
    let mut inward_sum = 0.0;
    for q in 0..8 {
        let theta = q as f64 * PI / 4.0;
        let (px, py) = (core_mm.0 + theta.cos(), core_mm.1 + theta.sin());
        let ix = ((px + 21.0) / dx_mm).round() as usize;
        let iy = ((py + 21.0) / dx_mm).round() as usize;
        let radial_inward = -(fx[[ix, iy, 1]] * theta.cos() + fy[[ix, iy, 1]] * theta.sin());
        if radial_inward > 0.0 {
            inward += 1;
        }
        inward_sum += radial_inward;
    }
    assert!(
        inward >= 6 && inward_sum > 0.0,
        "inward at {inward}/8 azimuths, mean inward {}",
        inward_sum / 8.0
    );
}
