//! Incubation-time criterion (Petrov et al. 2026): article-pinned tests.

use super::*;

/// Eq. (5) at T = 2 µs reproduces the article's two plotted Fig. 1
/// curves at their left edge (digitized polylines: 13,513 kPa at
/// τ = 15.5 µs and 15,874 kPa at τ = 16.8 µs; formula values
/// 0.1 MPa·(1.5·15.5/2)² = 13.514 MPa and 0.1 MPa·(1.5·16.8/2)² =
/// 15.876 MPa — the plotted curves are the two τ-bound curves).
#[test]
fn incubation_pulse_matches_fig1_curve_endpoints() {
    let params = IncubationTimeParams::petrov_2026_water_pulse();
    let lo = incubation_time_pulse_threshold(2.0e-6, params.tau_min, &params);
    let hi = incubation_time_pulse_threshold(2.0e-6, params.tau_max, &params);
    assert!(
        (lo - 13.514e6).abs() / 13.514e6 < 0.005,
        "τ_min curve at T=2µs: got {lo:.0}, expected ≈ 13.514 MPa"
    );
    assert!(
        (hi - 15.876e6).abs() / 15.876e6 < 0.005,
        "τ_max curve at T=2µs: got {hi:.0}, expected ≈ 15.876 MPa"
    );
}

/// The Besov et al. pulse data (digitized from the article's Fig. 1,
/// ±0.08 µs / ±0.21 MPa) lie inside the τ-interval band, except the
/// T = 6 µs point, which the article itself notes lies slightly outside
/// (above) the band — reproduced here: 1.803 MPa against a band top of
/// 1.764 MPa (+2.2 %).
#[test]
fn incubation_pulse_band_vs_besov_data() {
    let params = IncubationTimeParams::petrov_2026_water_pulse();
    // (T [µs], A* [MPa]) digitized from Fig. 1 markers.
    let data = [
        (2.9, 6.501),
        (3.2, 5.302),
        (4.0, 3.403),
        (4.5, 3.103),
        (4.8, 2.703),
        (6.0, 1.803),
    ];
    for (t_us, a_mpa) in data {
        let (lo, hi) = incubation_time_pulse_threshold_band(t_us * 1e-6, &params);
        let (lo, hi, a) = (lo / 1e6, hi / 1e6, a_mpa);
        if t_us < 6.0 {
            assert!(
                lo * 0.99 <= a && a <= hi * 1.01,
                "Besov point T={t_us} µs, A*={a} MPa outside band [{lo:.3}, {hi:.3}] MPa"
            );
        } else {
            assert!(
                a > hi && a < hi * 1.05,
                "Besov point T=6 µs should sit slightly above the band: A*={a}, band top {hi:.3}"
            );
        }
    }
}

/// φ(ξ) is continuous at ξ = 1: at T = τ the pulse threshold is
/// P_s·(α+1)^(1/α) = 0.1 MPa · 1.5² = 225.0 kPa from either branch.
#[test]
fn incubation_pulse_continuous_at_t_equals_tau() {
    let params = IncubationTimeParams::petrov_2026_water_pulse();
    let tau = params.tau_max;
    let at = incubation_time_pulse_threshold(tau, tau, &params);
    assert!(
        (at - 225.0e3).abs() / 225.0e3 < 0.001,
        "T=τ threshold: got {at:.0}, expected 225.0 kPa"
    );
    let below = incubation_time_pulse_threshold(tau * 0.999, tau, &params);
    let above = incubation_time_pulse_threshold(tau * 1.001, tau, &params);
    assert!((below - above).abs() / at < 0.01, "branch jump at ξ=1");
}

/// The article's printed Eq. (7) against its Fig. 2 curve 1
/// (digitized; the printed evaluation agrees with the digitized curve
/// to ≤ 6 % at every non-singular sample — see the validation
/// report). Figure parity lives on the article evaluation since
/// issue #1685; the production criterion function departs from the
/// printed curve at 1 MHz and inside the spike bands (see
/// `incubation_ultrasonic_at_1mhz_criterion_vs_article_curve`).
#[test]
fn incubation_ultrasonic_article_eq7_matches_fig2_curve1() {
    let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    // (f [kHz], digitized A* [kPa])
    let digitized = [
        (1.0, 15.0),
        (10.0, 16.0),
        (25.0, 20.0),
        (50.0, 187.0),
        (500.0, 8452.0),
        (1000.0, 28036.0),
    ];
    for (f_khz, dig_kpa) in digitized {
        let got = incubation_time_ultrasonic_threshold_article_eq7(f_khz * 1e3, &params) / 1e3;
        let rel = (got - dig_kpa).abs() / dig_kpa;
        assert!(
            rel < 0.06,
            "f={f_khz} kHz: got {got:.0} kPa, digitized {dig_kpa:.0} kPa (rel {rel:.3})"
        );
    }
}

/// Singular band of the article's printed Eq. (7): at 100 and 200 kHz
/// no τ in the identified interval gives a positive window integral
/// for the tension-centred window, so the *printed formula* diverges
/// — the article's plotted curve spikes above its frame in this
/// region. This is a property of the printed single-window
/// evaluation, not of the criterion: the production function (the
/// placement supremum) is finite there, as
/// `incubation_ultrasonic_finite_inside_former_singular_bands` pins.
#[test]
fn incubation_ultrasonic_article_eq7_singular_band_is_infinite() {
    let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    assert!(incubation_time_ultrasonic_threshold_article_eq7(100.0e3, &params).is_infinite());
    assert!(incubation_time_ultrasonic_threshold_article_eq7(200.0e3, &params).is_infinite());
}

/// Issue #1685: the criterion as stated (supremum over window
/// placement) is finite inside the printed formula's singular bands,
/// and its values there match the |H| evaluation cross-checked
/// against an independent brute-force oracle (the filer's NumPy
/// sliding-window computation, reproduced in the test below).
#[test]
fn incubation_ultrasonic_finite_inside_former_singular_bands() {
    let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    // Finite at the centres of all six former bands.
    for f_khz in [90.0, 215.0, 340.0, 464.0, 588.0, 712.0] {
        assert!(
            incubation_time_ultrasonic_threshold(f_khz * 1e3, &params).is_finite(),
            "f={f_khz} kHz (former singular band) must be finite"
        );
    }
    // (f [kHz], A* [kPa]) reference values from the |H| evaluation.
    let reference = [
        (70.0, 705.5),
        (100.0, 265.8),
        (119.0, 2198.0),
        (120.0, 2736.0),
        (200.0, 1655.0),
        (340.0, 3119.0),
    ];
    for (f_khz, ref_kpa) in reference {
        let got = incubation_time_ultrasonic_threshold(f_khz * 1e3, &params) / 1e3;
        let rel = (got - ref_kpa).abs() / ref_kpa;
        assert!(
            rel < 0.01,
            "f={f_khz} kHz: got {got:.1} kPa, reference {ref_kpa:.1} kPa (rel {rel:.4})"
        );
    }
}

/// Brute-force oracle for the ultrasonic criterion, independent of
/// the closed-form window integral: sample
/// $g(t) = \operatorname{sign}(\sin\omega t)|\sin\omega t|^\alpha$ on
/// a fine grid, build its cumulative trapezoid integral, slide a
/// τ-window over a full period of end times, and take the supremum of
/// the windowed mean — Theorem 4 evaluated literally. The threshold
/// is the minimum over a τ grid spanning the identified interval.
/// (Rust port of the independent NumPy oracle in issue #1685.)
fn brute_force_ultrasonic_threshold(frequency_hz: f64, params: &IncubationTimeParams) -> f64 {
    use std::f64::consts::PI;
    let omega = 2.0 * PI * frequency_hz;
    let period = 1.0 / frequency_hz;
    let mut best = f64::INFINITY;
    let n_tau = 27;
    for i in 0..n_tau {
        let tau = params.tau_min
            + (params.tau_max - params.tau_min) * (f64::from(i) / f64::from(n_tau - 1));
        let span = period + tau;
        let n = 80_001_usize;
        let dt = span / (n - 1) as f64;
        let mut cum = vec![0.0_f64; n];
        let mut g_prev = 0.0_f64;
        for k in 1..n {
            let s = (omega * (k as f64 * dt)).sin();
            let g = s.signum() * s.abs().powf(params.alpha);
            cum[k] = cum[k - 1] + 0.5 * (g_prev + g) * dt;
            g_prev = g;
        }
        let interp = |x: f64| -> f64 {
            let pos = (x / dt).clamp(0.0, (n - 1) as f64);
            let idx = pos.floor() as usize;
            if idx + 1 >= n {
                cum[n - 1]
            } else {
                let fr = pos - idx as f64;
                cum[idx] * (1.0 - fr) + cum[idx + 1] * fr
            }
        };
        let m = 20_001_usize;
        let mut max_mean = 0.0_f64;
        for j in 0..m {
            let te = tau + period * (j as f64 / (m - 1) as f64);
            let mean = (interp(te) - interp(te - tau)) / tau;
            if mean > max_mean {
                max_mean = mean;
            }
        }
        let a_star = params.static_threshold * (1.0 / max_mean).powf(1.0 / params.alpha);
        if a_star < best {
            best = a_star;
        }
    }
    best
}

/// Issue #1685's requested regression test: the production function
/// agrees with the brute-force sliding-window oracle at three
/// frequencies inside the printed formula's former singular bands.
#[test]
fn incubation_ultrasonic_matches_brute_force_oracle_inside_bands() {
    let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    for f_khz in [100.0, 200.0, 340.0] {
        let got = incubation_time_ultrasonic_threshold(f_khz * 1e3, &params);
        let oracle = brute_force_ultrasonic_threshold(f_khz * 1e3, &params);
        assert!(got.is_finite(), "f={f_khz} kHz must be finite");
        let rel = (got - oracle).abs() / oracle;
        assert!(
            rel < 0.02,
            "f={f_khz} kHz: closed form {got:.0} Pa vs brute-force oracle {oracle:.0} Pa \
             (rel {rel:.4})"
        );
    }
}

/// At 1 MHz the criterion (placement supremum) sits ≈ 13 % below the
/// article's printed curve: 24 777 kPa against the digitized
/// 28 036 kPa the printed evaluation reproduces. The departure is
/// deliberate (issue #1685): the printed Eq. (7) evaluates a single
/// window placement, the criterion takes the supremum.
#[test]
fn incubation_ultrasonic_at_1mhz_criterion_vs_article_curve() {
    let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    let criterion = incubation_time_ultrasonic_threshold(1.0e6, &params) / 1e3;
    let article = incubation_time_ultrasonic_threshold_article_eq7(1.0e6, &params) / 1e3;
    assert!(
        (criterion - 24777.0).abs() / 24777.0 < 0.01,
        "criterion at 1 MHz: got {criterion:.0} kPa, expected ≈ 24 777 kPa"
    );
    assert!(
        (article - 28036.0).abs() / 28036.0 < 0.06,
        "article curve at 1 MHz: got {article:.0} kPa, digitized 28 036 kPa"
    );
    assert!(
        criterion < article,
        "the criterion must sit below the single-window article evaluation at 1 MHz"
    );
}

/// Where the printed curve's minimising τ has H > 0, the placement
/// supremum changes nothing: the criterion and the article evaluation
/// coincide. Verified at every figure-pinned frequency outside the
/// bands except 1 MHz (the only pinned point that moves, pinned by
/// the test above).
#[test]
fn incubation_ultrasonic_evaluations_agree_where_h_positive() {
    let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    for f_khz in [1.0, 10.0, 25.0, 50.0, 150.0, 250.0, 300.0, 500.0] {
        let criterion = incubation_time_ultrasonic_threshold(f_khz * 1e3, &params);
        let article = incubation_time_ultrasonic_threshold_article_eq7(f_khz * 1e3, &params);
        let rel = (criterion - article).abs() / article;
        assert!(
            rel < 0.005,
            "f={f_khz} kHz: criterion {criterion:.0} Pa vs article {article:.0} Pa \
             (rel {rel:.5})"
        );
    }
}

/// Low-frequency limit of Eq. (7): A* → P_s as ωτ → 0.
#[test]
fn incubation_ultrasonic_low_frequency_limit() {
    let params = IncubationTimeParams::petrov_2026_water_ultrasonic();
    let got = incubation_time_ultrasonic_threshold(100.0, &params);
    assert!(
        (got - params.static_threshold).abs() / params.static_threshold < 0.01,
        "f=100 Hz: got {got:.0}, expected ≈ P_s = 15.0 kPa"
    );
}

/// Eq. (2) resonant radii: the article states 3.2 mm at 1 kHz and
/// 3.8 µm at 1 MHz (computed: 3.208 mm and 3.77 µm).
#[test]
fn resonant_radius_matches_article() {
    let r_1k = resonant_radius_for_frequency(1.0e3, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA);
    let r_1m = resonant_radius_for_frequency(1.0e6, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA);
    assert!(
        (r_1k - 3.2e-3).abs() / 3.2e-3 < 0.01,
        "R_r(1 kHz): got {r_1k:e}, expected ≈ 3.2 mm"
    );
    assert!(
        (r_1m - 3.8e-6).abs() / 3.8e-6 < 0.015,
        "R_r(1 MHz): got {r_1m:e}, expected ≈ 3.8 µm"
    );
}

/// The article's Blake comparison (Fig. 2, curve 2; digitized 101 kPa
/// at 1 kHz, 109 kPa at 1 MHz): kwavers' canonical `blake_threshold`
/// with vapour pressure neglected (the article's Eq. (1) convention)
/// reproduces it. With the canonical P_v the value sits ≈ 2.4 kPa
/// lower at 1 MHz — the documented vapour-pressure offset between the
/// article's formulation and kwavers' (see the #1249 note in this
/// module's incubation-time section docs).
#[test]
fn blake_via_kwavvers_matches_article_curve2() {
    for (f, dig_kpa) in [(1.0e3, 101.0), (1.0e6, 109.0)] {
        let r = resonant_radius_for_frequency(f, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA);
        let article = blake_threshold(ART_SIGMA, r, ART_P0, 0.0) / 1e3;
        assert!(
            (article - dig_kpa).abs() / dig_kpa < 0.015,
            "f={f}: article-form Blake {article:.1} kPa vs digitized {dig_kpa} kPa"
        );
        if f == 1.0e6 {
            let canonical = blake_threshold(ART_SIGMA, r, ART_P0, PV) / 1e3;
            let offset = article - canonical;
            assert!(
                (1.5..3.5).contains(&offset),
                "vapour-pressure offset at 1 MHz: {offset:.2} kPa (expected ≈ 2.4)"
            );
        }
    }
}

/// Guards: non-positive / NaN inputs ⇒ INFINITY for the incubation-time
/// functions and the resonant radius, per this module's convention.
#[test]
fn incubation_guards_return_infinity() {
    let params = IncubationTimeParams::petrov_2026_water_pulse();
    assert!(incubation_time_pulse_threshold(0.0, params.tau_min, &params).is_infinite());
    assert!(incubation_time_pulse_threshold(3.0e-6, 0.0, &params).is_infinite());
    assert!(incubation_time_pulse_threshold(f64::NAN, params.tau_min, &params).is_infinite());
    assert!(incubation_time_ultrasonic_threshold(0.0, &params).is_infinite());
    assert!(incubation_time_ultrasonic_threshold(-1.0e6, &params).is_infinite());
    assert!(incubation_time_ultrasonic_threshold(f64::NAN, &params).is_infinite());
    let bad = IncubationTimeParams {
        tau_min: 16.8e-6,
        tau_max: 15.5e-6,
        ..params
    };
    assert!(incubation_time_ultrasonic_threshold(1.0e6, &bad).is_infinite());
    assert!(
        resonant_radius_for_frequency(0.0, ART_P0, ART_SIGMA, ART_RHO, ART_KAPPA).is_infinite()
    );
    assert!(
        resonant_radius_for_frequency(1.0e3, ART_P0, ART_SIGMA, -ART_RHO, ART_KAPPA).is_infinite()
    );
}
