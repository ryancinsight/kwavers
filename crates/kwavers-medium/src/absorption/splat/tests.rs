use super::fit::brillouin_samples;
use super::sample::{design_direction, worst_error_at_direction};
use super::*;

/// The paper's §4.4 operating point: c = 1540 m/s,
/// α₀ = 0.5 dB MHz^(−y) cm⁻¹, y = 1.1, octave at f₀ = 3 MHz,
/// ppw = 6 at f₀, r = 0.30.
fn operating_point(dimension: usize) -> (SplatCalibrationContext, SplatMaterial) {
    let c = 1540.0;
    let f0 = 3.0e6;
    let dx = c / (6.0 * f0);
    let dt = 0.30 * dx / c;
    let ctx = SplatCalibrationContext {
        band_min_hz: f0,
        band_max_hz: 2.0 * f0,
        dx_m: dx,
        dt_s: dt,
        dimension,
    };
    // 0.5 dB/(MHz^y cm) in Np/m at 1 MHz: 50 dB/m * ln(10)/20.
    let alpha0 = 50.0 * (10.0_f64.ln() / 20.0);
    let material = SplatMaterial {
        sound_speed: c,
        alpha0_np_per_m_at_1mhz: alpha0,
        y: 1.1,
    };
    (ctx, material)
}

/// B1 pin (Stage 3): {1, Λ} worst in-band error at the design
/// direction, per y, against the replica values (paper Fig. 3(c)
/// in parentheses): 2.48 (2.5), 2.68 (2.7), 2.42 (2.4),
/// 1.75 (1.72), 0.72 (0.7), 1.60 (1.7) percent.
#[test]
fn b1_two_coefficient_errors_at_operating_point() {
    let (ctx, mut material) = operating_point(2);
    let pins = [
        (0.5, 2.48),
        (0.7, 2.68),
        (0.9, 2.42),
        (1.1, 1.75),
        (1.3, 0.72),
        (1.5, 1.60),
    ];
    for (y, pin_pct) in pins {
        material.y = y;
        let coeffs = calibrate_splat(&ctx, &material, SplatVariant::TwoCoefficient)
            .unwrap_or_else(|e| panic!("y = {y}: {e}"));
        let got_pct = 100.0 * coeffs.worst_in_band_rel_error;
        assert!(
            (got_pct - pin_pct).abs() < 0.2,
            "y = {y}: worst in-band error {got_pct:.2}% vs pin {pin_pct}%"
        );
    }
}

/// B2 pin (Stage 3): {1, Λ, Λ_d} worst band × angle error at
/// y = 1.1 within the paper's bounds: 0.84% (2D) / 1.14% (3D).
#[test]
fn b2_three_coefficient_isotropy_bounds() {
    for (dim, bound_pct) in [(2usize, 0.84f64), (3, 1.14)] {
        let (ctx, material) = operating_point(dim);
        let coeffs = calibrate_splat(&ctx, &material, SplatVariant::ThreeCoefficient)
            .unwrap_or_else(|e| panic!("d = {dim}: {e}"));
        let got_pct = 100.0 * coeffs.worst_in_band_rel_error;
        assert!(
            got_pct <= bound_pct + 0.1,
            "d = {dim}: worst band x angle error {got_pct:.2}% vs paper bound {bound_pct}%"
        );
    }
}

/// B3 pin (Stage 3): the {1, Λ} `Ã(y)` crossing of 1.0 lies in
/// the paper's bracket [1.70, 1.80] (replica: 1.7009), and the
/// guarded calibration refuses y above the ceiling.
#[test]
fn b3_two_coefficient_stability_ceiling() {
    let (ctx, mut material) = operating_point(2);
    let mut lo = 1.5f64;
    let mut hi = 2.0f64;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        material.y = mid;
        let (a_tilde, _) = splat_two_coefficient_unchecked(&ctx, &material);
        if a_tilde < 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    assert!(
        (1.70..=1.80).contains(&lo),
        "A_tilde crossing at y = {lo}, outside the paper bracket [1.70, 1.80]"
    );
    material.y = 1.9;
    assert!(calibrate_splat(&ctx, &material, SplatVariant::TwoCoefficient).is_err());
}

/// B3 pin, second half: the constrained four-coefficient fit at
/// y = 2 meets the paper's worst-error bounds (2.0% 2D / 4.3% 3D)
/// with G ∈ [0, 1] over the Brillouin zone (checked inside the
/// fit; here the error bound is asserted).
#[test]
fn b3_four_coefficient_at_y2() {
    for (dim, bound_pct) in [(2usize, 2.0f64), (3, 4.3)] {
        let (ctx, mut material) = operating_point(dim);
        material.y = 2.0;
        let coeffs = calibrate_splat(&ctx, &material, SplatVariant::FourCoefficient)
            .unwrap_or_else(|e| panic!("d = {dim}: {e}"));
        let got_pct = 100.0 * coeffs.worst_in_band_rel_error;
        assert!(
            got_pct <= bound_pct + 0.25,
            "d = {dim}: four-coefficient worst error {got_pct:.2}% vs paper bound {bound_pct}%"
        );
        // Constraint spot-check on a coarse zone grid.
        for row in brillouin_samples(dim, 9) {
            let g: f64 = row
                .iter()
                .zip([coeffs.a_tilde, coeffs.a2, coeffs.a4, coeffs.a_d2])
                .map(|(b, x)| b * x)
                .sum();
            assert!((0.0..=1.0).contains(&g), "G = {g} outside [0, 1]");
        }
    }
}

/// B4 pin (Stage 3): the one-octave limit — worst {1, Λ} error
/// at the design direction grows past 5% by 2 octaves of
/// *demanded* bandwidth. The production guard refuses bands
/// over one octave outright; this test pins the underlying
/// numbers by widening the context struct directly (the fit
/// functions do not re-validate).
#[test]
fn b4_one_octave_limit_is_real() {
    let (mut ctx, material) = operating_point(2);
    // Bypass validate(): construct the wide-band context the
    // guard would refuse, to score the raw two-coefficient fit.
    ctx.band_max_hz = 4.0 * ctx.band_min_hz;
    let (a_tilde, a2) = splat_two_coefficient_unchecked(&ctx, &material);
    let coeffs = SplatCoefficients {
        a_tilde,
        a2,
        a4: 0.0,
        a_d2: 0.0,
        variant: SplatVariant::TwoCoefficient,
        worst_in_band_rel_error: 0.0,
    };
    let n = design_direction(2);
    let err = worst_error_at_direction(&ctx, &material, &coeffs, &n, 81);
    assert!(
        err > 0.05,
        "two-octave worst error {err} should exceed 5% (paper: 13.3%)"
    );
    // And the guard itself:
    assert!(ctx.validate().is_err());
}

/// Regime guards: over-octave band, a4 at a fine band top, and
/// Auto resolution.
#[test]
fn regime_guards() {
    let (mut ctx, material) = operating_point(2);
    ctx.band_max_hz = 2.5 * ctx.band_min_hz;
    assert!(calibrate_splat(&ctx, &material, SplatVariant::ThreeCoefficient).is_err());

    // Fine band top: ppw(f_max) = 8 > 3.5 refuses the a4 form.
    let (mut ctx2, mut material2) = operating_point(2);
    ctx2.dx_m = 1540.0 / (16.0 * 3.0e6); // ppw 16 at f0, 8 at 2f0
    ctx2.dt_s = 0.30 * ctx2.dx_m / 1540.0;
    material2.y = 2.0;
    assert!(calibrate_splat(&ctx2, &material2, SplatVariant::FourCoefficient).is_err());

    // Auto: y = 1.1 resolves to three-coefficient; y = 2.0 (Ã >= 1
    // for the two-coefficient form) resolves to four-coefficient.
    let (ctx3, mut material3) = operating_point(2);
    let auto1 = calibrate_splat(&ctx3, &material3, SplatVariant::Auto).unwrap();
    assert_eq!(auto1.variant, SplatVariant::ThreeCoefficient);
    material3.y = 2.0;
    let auto2 = calibrate_splat(&ctx3, &material3, SplatVariant::Auto).unwrap();
    assert_eq!(auto2.variant, SplatVariant::FourCoefficient);
}

/// The gain at θ = 0 is exactly Ã (the filter is the identity on
/// a constant field up to the flat multiplier), and a lossless
/// material calibrates to the identity filter.
#[test]
fn identity_limits() {
    let (ctx, mut material) = operating_point(3);
    material.alpha0_np_per_m_at_1mhz = 0.0;
    let coeffs = calibrate_splat(&ctx, &material, SplatVariant::ThreeCoefficient).unwrap();
    assert!((coeffs.a_tilde - 1.0).abs() < 1e-9);
    assert!(coeffs.a2.abs() < 1e-9 && coeffs.a_d2.abs() < 1e-9);
    let (ctx2, material2) = operating_point(2);
    let c2 = calibrate_splat(&ctx2, &material2, SplatVariant::TwoCoefficient).unwrap();
    assert!((splat_gain(&c2, &[0.0, 0.0]) - c2.a_tilde).abs() < 1e-15);
}
