use eunomia::Complex;

// ═══════════════════════════════════════════════════════════════════════════════
// Mie Acoustic Scattering — Compressible Fluid Sphere
// ═══════════════════════════════════════════════════════════════════════════════
//
// # Theorem (Anderson 1950; Morse & Ingard 1968 §8.3)
//
// For a fluid sphere of radius R, interior wavenumber k_b = ω/c_b and density ρ_b,
// embedded in a medium with k_l = ω/c_l and density ρ_l, the partial-wave scattering
// coefficients are:
//
//         ρ_b·jₙ(k_b·R)·D[jₙ](k_l·R)  −  ρ_l·jₙ(k_l·R)·D[jₙ](k_b·R)
// aₙ = − ─────────────────────────────────────────────────────────────────
//         ρ_b·jₙ(k_b·R)·D[hₙ](k_l·R)  −  ρ_l·hₙ⁽¹⁾(k_l·R)·D[jₙ](k_b·R)
//
// where D[fₙ](x) = x·fₙ₋₁(x) − n·fₙ(x) (derivative of x·fₙ(x)),
// jₙ = spherical Bessel first kind, hₙ⁽¹⁾ = jₙ + i·yₙ (Hankel, outgoing).
//
// The far-field backscattering (θ = π) form function is:
//   f_bs = (2i/k_l) Σₙ₌₀^{N_max} (2n+1)·(−1)ⁿ·aₙ
//
// # Algorithm
//
// 1. Get regular waves and exterior Neumann values from Leto. Use
//    adjacent orders for derivatives. For nearly equal wavenumbers
//    evaluate changes in the regular wave and derivative together.
// 2. For real media the denominator has the form a + ib, where a is
//    also the numerator. Evaluate the complex ratio using the smaller
//    of |a/b| and |b/a| to avoid squaring large Hankel amplitudes.
// 3. Sum from the monopole through a size-dependent truncation order.
//
// # References
//
// - Anderson, V. C. (1950). Sound scattering from a fluid sphere.
//   J. Acoust. Soc. Am. 22(4):426–431.
// - Morse, P. M. & Ingard, K. U. (1968). Theoretical Acoustics. McGraw-Hill, §8.3.
// - Nussenzveig, H. M. (1992). Diffraction Effects in Semiclassical Scattering.
//   Cambridge University Press — partial-wave convergence criterion.
// - Abramowitz, M. & Stegun, I. A. (1965). Handbook of Mathematical Functions §10.1.

// ─── Internal f64 helpers — prevent f32 overflow for large-order Bessel terms ───
//
// Spherical Neumann yₙ(x) ~ −(2n−1)!!/x^(n+1) for small x, which overflows f32
// for n ≳ 15 at ka ≪ 1. All intermediate Mie arithmetic is therefore done in f64;
// the public API casts back to f32 at the very end.

use leto_special::{spherical_bessel_j, spherical_bessel_j_sequence, spherical_bessel_y};

/// Evaluate −a/(a + ib) for a real, lossless medium.
fn partial_wave(a: f64, b: f64) -> Complex<f64> {
    if a.abs() > b.abs() {
        let ratio = b / a;
        let scale = 1.0 / (1.0 + ratio * ratio);
        Complex::new(-scale, ratio * scale)
    } else {
        let ratio = a / b;
        let imag = ratio / (1.0 + ratio * ratio);
        Complex::new(-ratio * imag, imag)
    }
}

/// Interior impedance `D[j_n]/j_n` when the common factor j_n is
/// too small to use in the scattering fraction. For 0 ≤ x ≤ n,
/// r_n = x j_{n+1}/j_n = x²/(2n+3 − r_{n+1}). Bracket the tail
/// by 0 ≤ r_k ≤ x and propagate until both endpoints agree.
#[cold]
fn interior_impedance(n: f64, x: f64) -> f64 {
    let mut depth = 8;
    loop {
        let (mut lo, mut hi) = (0.0, x);
        for offset in (0..depth).rev() {
            let d = 2.0 * (n + f64::from(offset)) + 3.0;
            lo = x * x / (d - lo);
            hi = x * x / (d - hi);
        }
        let value = n + 1.0 - lo;
        if hi - lo <= f64::EPSILON * value || depth >= 4096 {
            return value;
        }
        depth *= 2;
    }
}

/// Differences in the interior regular wave and its derivative for
/// nearly equal wavenumbers. Subtracting two rounded waves can lose
/// the entire backscatter signal when the media are almost matched.
///
/// Write J(t) = j_n(x(1+t)), D(t) = (z j_n(z))' at z = x(1+t).
/// The radial equation gives (1+t)J' = D-J and
/// `(1+t)D' = [n(n+1)-x²(1+t)²]J`. Accumulate only nonconstant terms.
#[cold]
fn wave_change(n: f64, x: f64, h: f64, j: f64, d: f64) -> (f64, f64) {
    let x2 = x * x;
    let eigenvalue = n * (n + 1.0) - x2;
    let (mut j0, mut j1, mut j2, mut d0) = (j, 0.0, 0.0, d);
    let (mut dj, mut dd, mut power) = (0.0, 0.0, h);
    for k in 1..=8 {
        let k = f64::from(k);
        let next_j = d0 / k - j0;
        let next_d = (eigenvalue * j0 - x2 * (2.0 * j1 + j2) - (k - 1.0) * d0) / k;
        dj += power * next_j;
        dd += power * next_d;
        power *= h;
        (j0, j1, j2, d0) = (next_j, j0, j1, next_d);
    }
    (dj, dd)
}

/// Accumulate the weighted alternating sum with the supplied cutoff.
/// The common short series fits in two 32-order buffers (512 bytes).
/// The larger buffers occupy 2 KiB and cover kR up to 91.
/// Use the scalar provider for any remaining orders without truncating.
fn mie_sum(xl: f64, xb: f64, rho_l: f64, rho_b: f64, last: usize) -> Complex<f64> {
    // Bound both the phase change and the fractional change raised
    // to the highest order. Eight terms suffice for this small interval.
    let h = (xb - xl) / xl;
    let close = xl > 0.0 && h.abs() * (last as f64 + 1.0) <= 0.04;
    // Select the series once so the common loop never evaluates the
    // weak-contrast branch or looks up orders past the buffer.
    if close {
        mie_orders::<128, true>(xl, xb, rho_l, rho_b, last, h)
    } else if last < 32 {
        mie_orders::<32, false>(xl, xb, rho_l, rho_b, last, h)
    } else {
        mie_orders::<128, false>(xl, xb, rho_l, rho_b, last, h)
    }
}

fn mie_orders<const CAPACITY: usize, const CLOSE: bool>(
    xl: f64,
    xb: f64,
    rho_l: f64,
    rho_b: f64,
    last: usize,
    h: f64,
) -> Complex<f64> {
    let mut exterior = [0.0; CAPACITY];
    let mut interior = [0.0; CAPACITY];
    let count = last.saturating_add(1).min(CAPACITY);
    spherical_bessel_j_sequence(xl, &mut exterior[..count]);

    let mut sum = Complex::new(0.0, 0.0);
    // A single exterior sequence supplies both fields in the weak-contrast
    // expansion. Retain both at small arguments for the monopole and the
    // case where an interior wave needs rescaling before division.
    let reuse = CLOSE && xl >= 1.0 && xb >= 1.0;
    if !reuse {
        spherical_bessel_j_sequence(xb, &mut interior[..count]);
    }
    let (mut prev_l, mut prev_b, mut prev_y) = (0.0, 0.0, 0.0);
    for n in 0..=last {
        let jl = if CAPACITY == 32 {
            exterior[n]
        } else {
            exterior[..count]
                .get(n)
                .copied()
                .unwrap_or_else(|| spherical_bessel_j(n, xl))
        };
        let yl = spherical_bessel_y(n, xl);
        // For a tiny positive exterior argument, a divergent y_n
        // makes the regular-to-outgoing ratio smaller than binary32
        // can represent even after multiplying by 2/k_l. Avoid
        // forming infinities of opposite signs in the denominator.
        if yl == f64::NEG_INFINITY
            && xl > 0.0
            && xl <= 1.0
            && xb > 0.0
            && rho_l > 0.0
            && rho_b > 0.0
            && n > 0
        {
            break;
        }
        let order = n as f64;
        let (dl, dy) = if n == 0 {
            (xl.cos(), xl.sin())
        } else {
            (xl * prev_l - order * jl, xl * prev_y - order * yl)
        };
        (prev_l, prev_y) = (jl, yl);

        let change = || {
            let (dj, dd) = wave_change(order, xl, h, jl, dl);
            let a = (rho_b - rho_l) * jl * dl + (rho_b * dj * dl - rho_l * jl * dd);
            (a, jl + dj, dl + dd)
        };
        let (a, jb, db) = if reuse {
            change()
        } else {
            let jb = if CAPACITY == 32 {
                interior[n]
            } else {
                interior[..count]
                    .get(n)
                    .copied()
                    .unwrap_or_else(|| spherical_bessel_j(n, xb))
            };
            let db = if n == 0 {
                xb.cos()
            } else {
                xb * prev_b - order * jb
            };
            prev_b = jb;
            // Scale both terms by the same interior amplitude before
            // either product can underflow. Keep the unscaled previous
            // order for the next derivative.
            let (jb, db) = if jb.abs() < 1e-240 && xb > 0.0 && xb <= order {
                (1.0, interior_impedance(order, xb))
            } else {
                (jb, db)
            };
            // At small x, cos(x) and j0(x) both round to one. Use
            // cos(x) = j0(x) − x j1(x) to retain the O(x²) monopole.
            let a = if n == 0 && count > 1 && xl.abs().max(xb.abs()) <= 1.0 {
                (rho_b - rho_l) * jl * jb
                    + (rho_l * jl * xb * interior[1] - rho_b * jb * xl * exterior[1])
            } else if CLOSE && jl.abs() >= 1e-230 {
                change().0
            } else {
                rho_b * jb * dl - rho_l * jl * db
            };
            (a, jb, db)
        };
        let b = rho_b * jb * dy - yl * (rho_l * db);
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        sum += partial_wave(a, b) * ((2.0 * order + 1.0) * sign);
    }
    sum
}

/// The transition region near n = x broadens on the scale x^(1/3).
/// Ten extra orders suffice at small x but can discard significant
/// terms at large x, especially in backscatter from similar media.
/// Eight transition widths is an empirical margin for binary32.
/// The independent oracle checks the sum at still higher orders.
fn last_order(x: f64) -> Option<usize> {
    // Below (10/8)³ the minimum applies without evaluating a cube root.
    let margin = if x <= 1.953125 {
        10
    } else {
        (8.0 * x.cbrt()).ceil() as usize
    };
    (x.ceil() as usize).checked_add(margin)
}

/// Far-field backscattering form function f_bs for acoustic Mie scattering.
///
/// # Theorem
/// At θ = π (backscatter):
/// ```text
/// f_bs = (2i/k_l) Σₙ₌₀^{N_max} (2n+1)·(−1)ⁿ·aₙ
/// ```
/// Series truncated at N_max = ⌈x⌉ + max(10, ⌈8∛x⌉), where x = k_l·R.
///
/// Internal arithmetic is f64 to prevent Hankel-function overflow at small ka;
/// result is downcast to f32 for the PINN computation pipeline.
///
/// The scattered far field at distance d, phase k_l·d is:
/// ```text
/// p_sc(d) ∝ (f_bs.re·cos(k_l·d) − f_bs.im·sin(k_l·d)) / d
/// ```
///
/// # Arguments
/// * `k_l`   – exterior wavenumber \[1/m\]
/// * `k_b`   – interior (bubble) wavenumber \[1/m\]
/// * `rho_l` – exterior density \[kg/m³\]
/// * `rho_b` – interior density \[kg/m³\]
/// * `r`     – bubble radius \[m\]
pub fn mie_backscatter_form_function(
    k_l: f32,
    k_b: f32,
    rho_l: f32,
    rho_b: f32,
    r: f32,
) -> Complex<f32> {
    // Promote to f64 to avoid overflow in high-order Hankel functions at small ka.
    let (k_l64, k_b64, rho_l64, rho_b64, r64) =
        (k_l as f64, k_b as f64, rho_l as f64, rho_b as f64, r as f64);

    let Some(n_max) = last_order(k_l64 * r64) else {
        return Complex::new(f32::NAN, f32::NAN);
    };
    let sum = mie_sum(k_l64 * r64, k_b64 * r64, rho_l64, rho_b64, n_max);
    let result = sum * Complex::new(0.0, 2.0 / k_l64);
    Complex::new(result.re as f32, result.im as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_AIR};
    use kwavers_core::constants::tissue_acoustics::DENSITY_AIR;

    #[test]
    fn test_spherical_bessel_j0_known_values() {
        // j₀(x) = sin(x)/x; j₀(1) = sin(1) ≈ 0.84147
        let j0_1 = spherical_bessel_j(0, 1.0_f64);
        assert!((j0_1 - 1.0_f64.sin()).abs() < 1e-12, "j₀(1) = {j0_1}");

        // j₀(π) ≈ 0 (first root of j₀)
        let j0_pi = spherical_bessel_j(0, std::f64::consts::PI);
        assert!(j0_pi.abs() < 1e-10, "j₀(π) ≈ 0; got {j0_pi}");

        // j₀(0) = 1 (L'Hôpital limit)
        let j0_0 = spherical_bessel_j(0, 0.0_f64);
        assert!((j0_0 - 1.0).abs() < 1e-15, "j₀(0) = {j0_0}");
    }

    #[test]
    fn test_spherical_bessel_j1_known_values() {
        // j₁(x) = sin(x)/x² − cos(x)/x
        let x = 2.0_f64;
        let expected = x.sin() / (x * x) - x.cos() / x;
        let computed = spherical_bessel_j(1, x);
        assert!(
            (computed - expected).abs() < 1e-14,
            "j₁(2): got {computed}, want {expected}"
        );

        // j₁(0) = 0 (limit)
        let j1_0 = spherical_bessel_j(1, 1e-12_f64);
        assert!(j1_0.abs() < 1e-10, "j₁(0) ≈ 0; got {j1_0}");
    }

    #[test]
    fn test_mie_rayleigh_monotone_and_scaling() {
        // For a gas bubble (ρ_b ≪ ρ_l) with k_l·R ≪ 1:
        //
        // - n=0 monopole (density contrast): |a_0| ≈ (ρ_l−ρ_b)/ρ_l · (k_l·R) → |f_bs| ∝ R
        // - n=1 dipole  (density contrast): |a_1| ≈ (2/3)·(k_l·R)³·|(ρ_b−ρ_l)/(2ρ_b+ρ_l)|
        //
        // The n=0 term dominates for a gas bubble in water (ρ_b/ρ_l ≈ 0.0012).
        // Dominant scaling: |f_bs| ≈ 2·R → ratio |f_bs(r1)|/|f_bs(r2)| ≈ r1/r2 = 0.5
        //
        // Reference: Anderson (1950) J. Acoust. Soc. Am. 22:426, eq. 14-16.
        let c_l = kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM as f32; // water [m/s]
        let c_b = SOUND_SPEED_AIR as f32; // 343.0 m/s — air at 20°C
        let rho_l = DENSITY_WATER_NOMINAL as f32; // ≈ 998.0 kg/m³
        let rho_b = DENSITY_AIR as f32; // 1.204 kg/m³ — air at 20°C

        let f = 1e5_f32; // 100 kHz
        let omega = 2.0 * std::f32::consts::PI * f;
        let k_l = omega / c_l;
        let k_b = omega / c_b;

        let r1 = 0.01_f32 / k_l; // ka = 0.01
        let r2 = 0.02_f32 / k_l; // ka = 0.02

        let f1 = mie_backscatter_form_function(k_l, k_b, rho_l, rho_b, r1).norm();
        let f2 = mie_backscatter_form_function(k_l, k_b, rho_l, rho_b, r2).norm();

        // Larger bubble must scatter more
        assert!(f2 > f1, "|f_bs| must increase with R: f1={f1}, f2={f2}");

        // For ka ≪ 1, n=0 dominates: |f_bs| ≈ 2·R  → ratio = r1/r2 = 0.5
        let ratio = f1 / f2;
        let expected = r1 / r2; // = 0.5 for n=0 monopole dominance
        assert!(
            (ratio - expected).abs() < 0.15 * expected,
            "Rayleigh monopole ratio {ratio:.4} ≠ expected {expected:.4} (±15%)"
        );
    }

    #[test]
    fn test_mie_series_convergence() {
        // N_max and N_max+5 should agree to < 1e-4 relative error.
        // Verified by comparing mie_backscatter_form_function at ka = 1 with increased truncation.
        let k_l = 100.0_f32;
        let k_b = 1000.0_f32; // test wavenumber [m⁻¹] — abstract geometry parameter
        let rho_l = DENSITY_WATER_NOMINAL as f32; // ≈ 998.0 kg/m³
        let rho_b = DENSITY_AIR as f32; // 1.204 kg/m³
        let r = 1e-2_f32; // ka ≈ 1

        let f_nominal = mie_backscatter_form_function(k_l, k_b, rho_l, rho_b, r);

        // Manually compute with N_max+5 extra terms using f64 internals
        let (k_l64, k_b64, rho_l64, rho_b64, r64) =
            (k_l as f64, k_b as f64, rho_l as f64, rho_b as f64, r as f64);
        let n_max_extra = last_order(k_l64 * r64).expect("finite order") + 5;
        let sum = mie_sum(k_l64 * r64, k_b64 * r64, rho_l64, rho_b64, n_max_extra);
        let i = Complex::new(0.0_f64, 1.0_f64);
        let f_extra_64 = sum * (i * 2.0_f64 / k_l64);
        let f_extra = Complex::new(f_extra_64.re as f32, f_extra_64.im as f32);

        let rel_err = (f_nominal - f_extra).norm() / f_extra.norm().max(1e-30);
        assert!(
            rel_err < 1e-4,
            "Mie series not converged: rel_err = {rel_err}"
        );
    }

    #[test]
    fn mie_preserves_weak_contrast_and_physical_radius() {
        // Rounded 100-digit references for adjacent binary32 media
        // and a non-unit radius with both densities specified.
        for (kl, kb, rl, rb, radius, re, im) in [
            (
                117.0,
                117.0_f32.next_up(),
                1000.0,
                1000.0_f32.next_up(),
                1.0,
                -3.359_700_3e-10_f32,
                1.363_809_7e-14_f32,
            ),
            (
                400.0,
                400.0_f32.next_up(),
                1000.0,
                1000.0_f32.next_up(),
                1.0,
                -6.992_194_4e-9,
                -4.837_543_7e-13,
            ),
            (
                921.533_9,
                4_030.031_5,
                998.2,
                1.204,
                0.002,
                -0.002_057_672_2,
                0.000_717_327_5,
            ),
        ] {
            let value = mie_backscatter_form_function(kl, kb, rl, rb, radius);
            assert!(value.re.to_bits().abs_diff(re.to_bits()) <= 1);
            assert!(value.im.to_bits().abs_diff(im.to_bits()) <= 1);
        }
    }

    #[test]
    fn seven_and_a_half_mhz_backscatter_converges_past_order_133() {
        // 4 mm radius, sound speeds 1540 and 1550 m/s. Use the exact
        // binary32 wavenumbers rounded from 2πf/c. At k_l R ≈ 122.4,
        // stopping at order 133 leaves 13.5% relative error in the sum.
        // The 100-digit half-integer reference and a separate 150-digit
        // recurrence through order 229 give the same rounded components.
        let z = mie_backscatter_form_function(30_599.928, 30_402.51, 1025.0, 1020.0, 0.004);
        assert_eq!(z.re.to_bits(), 3.196_347e-7_f32.to_bits());
        assert_eq!(z.im.to_bits(), (-4.947_388_6e-7_f32).to_bits());
    }

    #[test]
    fn nearly_matched_media_retain_the_rounded_real_component() {
        // Direct complex ratios at 100 digits. Subtracting two independently
        // rounded waves previously lost one binary32 ULP in each case.
        for (kb, rho, expected) in [
            (117.011_7_f32, 1000.0, 2.044_875_1e-6_f32),
            (117.007_41_f32, 1000.0_f32.next_up(), 1.849_314_7e-6_f32),
        ] {
            let z = mie_backscatter_form_function(117.0, kb, 1000.0, rho, 1.0);
            assert_eq!(z.re.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn mie_converges_beyond_ten_extra_orders() {
        // 100-digit half-integer Bessel and Hankel sums. Adding ten
        // further orders leaves both rounded components unchanged.
        for (x, y, rho, re, im) in [
            (117.0_f32, 400.0, 1.2, 0.050_369_095_f32, -1.035_472_f32),
            (118.0, 420.0, 1.2, -0.962_917_1, 0.361_687_5),
            (400.0, 10.0, 1000.0, 0.452_427_7, 0.806_233_3),
        ] {
            let z = mie_backscatter_form_function(x, y, 1000.0, rho, 1.0);
            assert!(z.re.to_bits().abs_diff(re.to_bits()) <= 1);
            assert!(z.im.to_bits().abs_diff(im.to_bits()) <= 1);
        }
    }

    #[test]
    fn mie_matches_independent_fixed_order_references() {
        // mpmath at 75 digits, exact binary32 inputs, half-integer J and H,
        // D[f_n]=(n+1)f_n−xf_{n+1}. Same monopole-inclusive cutoff. The last
        // two inputs exercise both sides of the 128-order cache boundary.
        for (x, y, density, re, im) in [
            (
                1e-6_f32,
                4.3e-6_f32,
                1.2_f32,
                1.997_6_f32,
                -1.995_202_9e-6_f32,
            ),
            (1e-30, 4.3e-30, 1.2, 1.997_6, -1.995_202_9e-30),
            (1e-12, 2e-12, 1000.0, -2e-24, 0.0),
            (1e-6, 2e-6, 1000.0, -2e-12, -2e-30),
            (0.01, 0.043, 1.2, 1.997_266, -0.019_951_336),
            (1.0, 4.3, 1.2, -0.173_354_64, -1.145_792_7),
            (1.0, 1.001, 1000.0, -0.000_871_770_6, -5.871_75e-7),
            (7.0, 3.0, 998.0, 0.124_109_76, 0.377_720_03),
            (50.0, 40.0, 850.0, 0.048_539_41, -0.005_471_963_4),
            (95.0, 340.0, 1.2, 0.266_814_65, -0.709_584_36),
            (118.0, 0.1, 1.2, -0.914_490_34, 0.330_272_23),
            (400.0, 10.0, 1000.0, 0.470_883_13, 0.806_076_4),
            (1e-35, 5.0, 1.2, 2.001_622_7, -2.003_246_7e-35),
            (117.0, 400.0, 1.2, 0.048_660_78, -1.035_470_8),
            (118.0, 420.0, 1.2, -0.961_158_04, 0.361_686_3),
        ] {
            // Preserve a check of the original partial sum separately
            // from convergence of the public form function.
            let x64 = f64::from(x);
            let sum = mie_sum(
                x64,
                f64::from(y),
                1000.0,
                f64::from(density),
                x64.ceil() as usize + 10,
            );
            let z = Complex::new((-2.0 * sum.im / x64) as f32, (2.0 * sum.re / x64) as f32);
            for (got, want) in [(z.re, re), (z.im, im)] {
                assert!(
                    (got - want).abs() <= f32::EPSILON * want.abs(),
                    "x={x}: {got} vs {want}"
                );
            }
        }
        let weak = mie_sum(
            117.0,
            f64::from(117.0_f32.next_up()),
            1000.0,
            f64::from(1000.0_f32.next_up()),
            127,
        );
        assert!(
            ((-2.0 * weak.im / 117.0) as f32)
                .to_bits()
                .abs_diff((-2.594_068_4e-11_f32).to_bits())
                <= 1
        );
        assert!(
            ((2.0 * weak.re / 117.0) as f32)
                .to_bits()
                .abs_diff(1.363_813_3e-14_f32.to_bits())
                <= 1
        );
        for x in [0.1, 7.0] {
            let z = mie_backscatter_form_function(x, x, 1000.0, 1000.0, 1.0);
            assert_eq!(z, Complex::new(0.0, 0.0));
        }
    }
}
