use super::*;
use eunomia::assert_relative_eq;
use eunomia::Complex;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use leto::Array3;

#[test]
fn apply_frequency_domain_scales_frequency_planes() {
    let config = PowerLawAbsorption::new(
        ReciprocalLength::from_base(2.0),
        Frequency::from_base(MHZ_TO_HZ),
        Dimensionless::from_base(1.0),
        false,
    )
    .expect("valid loss");
    let model = PowerLawModel::new(config);
    let initial = Complex::new(2.0, -1.0);
    let mut spectrum = Array3::from_elem([2, 2, 1], initial);
    let distance = 0.25;

    model
        .apply_frequency_domain(
            &mut spectrum,
            &[0.0, MHZ_TO_HZ].map(Frequency::from_base),
            Length::from_base(distance),
        )
        .expect("valid spectrum");

    assert_eq!(spectrum[[0, 0, 0]], initial);
    assert_eq!(spectrum[[0, 1, 0]], initial);

    let attenuation = (-2.0 * distance).exp();
    let expected = initial * attenuation;
    for j in 0..2 {
        assert_relative_eq!(spectrum[[1, j, 0]].re, expected.re, epsilon = 1e-12);
        assert_relative_eq!(spectrum[[1, j, 0]].im, expected.im, epsilon = 1e-12);
    }
}

#[test]
fn apply_frequency_domain_rejects_frequency_axis_mismatch() {
    let model = PowerLawModel::new(PowerLawAbsorption::default());
    let mut spectrum = Array3::from_elem([2, 1, 1], Complex::new(1.0, 0.0));

    assert!(model
        .apply_frequency_domain(
            &mut spectrum,
            &[Frequency::from_base(MHZ_TO_HZ)],
            Length::from_base(1.0)
        )
        .is_err());
}

#[test]
fn np_m_conversion_round_trips_against_its_inverse() {
    for &(alpha_db, y, f) in &[
        (0.5_f64, 1.1_f64, 1.0e6_f64),
        (0.75, 1.5, 3.0e6),
        (0.25, 0.4, 5.0e5),
    ] {
        let np_m = power_law_db_cm_to_np_m(alpha_db, y, f);
        let back = np_m_to_power_law_db_cm(np_m, f, y);
        assert!(
            (back - alpha_db).abs() < 1e-12 * alpha_db,
            "round trip {alpha_db} -> {np_m} -> {back}"
        );
    }
    // At the reference frequency the exponent drops out and the conversion
    // is exactly dB/cm -> Np/m.
    let at_ref = power_law_db_cm_to_np_m(1.0, 1.7, 1.0e6);
    assert!((at_ref - 100.0 / 8.685_889_638_065_035).abs() < 1e-12);
    assert_eq!(power_law_db_cm_to_np_m(1.0, 1.0, 0.0), 0.0);
}

#[test]
fn test_power_law_db_cm_to_np_omega_m_matches_kwave_reference() {
    let got = power_law_db_cm_to_np_omega_m(0.75, 1.5);
    let expected: f64 = 5.482_481_235_081_536e-10;
    // The conversion contains six rounded elementary operations and a
    // libm `powf` call. Sixteen ulps bounds this composed forward error
    // at the reference magnitude while retaining k-Wave as the oracle.
    let tolerance = 16.0 * f64::EPSILON * expected.abs().max(got.abs());
    assert!(
        (got - expected).abs() <= tolerance,
        "conversion mismatch: got {got}, expected {expected}, tolerance {tolerance}"
    );
}

#[test]
fn np_m_to_db_cm_round_trips_at_frequency() {
    // A target attenuation [Np/m] at a drive frequency must convert to a
    // power-law prefactor that reproduces exactly that attenuation at f.
    let alpha_target_np_m = 37.0;
    let f = 0.5e6;
    let y = 1.1;
    let db_cm = np_m_to_power_law_db_cm(alpha_target_np_m, f, y);
    let alpha_si = power_law_db_cm_to_np_omega_m(db_cm, y);
    let omega = 2.0 * std::f64::consts::PI * f;
    let recovered = alpha_si * omega.powf(y);
    assert!(
        (recovered - alpha_target_np_m).abs() <= 1e-9 * alpha_target_np_m,
        "round-trip: target={alpha_target_np_m} Np/m, recovered={recovered} Np/m"
    );
}

#[test]
fn np_m_to_db_cm_guards_nonpositive_frequency() {
    assert_eq!(np_m_to_power_law_db_cm(10.0, 0.0, 1.1), 0.0);
    assert_eq!(np_m_to_power_law_db_cm(10.0, -1.0, 1.1), 0.0);
}

#[test]
fn omega_inverse_round_trips_against_forward() {
    for &(db, y) in &[(0.75_f64, 1.5_f64), (0.5, 1.1), (2.0, 2.0)] {
        let si = power_law_db_cm_to_np_omega_m(db, y);
        let back = np_omega_m_to_power_law_db_cm(si, y);
        assert!(
            (back - db).abs() <= 8.0 * f64::EPSILON * db.abs().max(1e-300),
            "omega round trip {db} -> {si} -> {back}"
        );
    }
}

#[test]
fn hz_prefactor_matches_at_frequency_form_at_1hz() {
    // The Np/(m·Hz^y) prefactor is the at-frequency form at 1 Hz exactly.
    for &(alpha_db, y) in &[(0.5_f64, 1.1_f64), (0.75, 1.5), (2.0, 2.0)] {
        let prefac = power_law_db_cm_to_np_m_hz(alpha_db, y);
        let at_1hz = power_law_db_cm_to_np_m(alpha_db, y, 1.0);
        assert!(
            (prefac - at_1hz).abs() <= 4.0 * f64::EPSILON * at_1hz.abs().max(1e-300),
            "Hz prefactor {prefac} != at-1Hz {at_1hz}"
        );
    }
}
#[test]
fn fractional_absorption_uses_declared_reference_and_rejects_invalid_axis_atomically() {
    let subscriber = tracing_subscriber::fmt()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .with_test_writer()
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let (law, reference) = tracing::info_span!("arrange").in_scope(|| {
            let reference = Frequency::from_base(2.0 * MHZ_TO_HZ);
            let law = PowerLawAbsorption::new(
                ReciprocalLength::from_base(6.0),
                reference,
                Dimensionless::from_base(1.5),
                false,
            )
            .expect("valid reference loss");
            (law, reference)
        });
        let (loss_at_reference, loss_at_four_times_reference, untouched, failure) =
            tracing::info_span!("act").in_scope(|| {
                let mut wave = Array3::from_elem([2, 1, 1], Complex::new(2.0, -1.0));
                let result = PowerLawModel::new(law).apply_frequency_domain(
                    &mut wave,
                    &[reference, Frequency::from_base(f64::NAN)],
                    Length::from_base(0.125),
                );
                (
                    law.absorption_at_frequency(reference)
                        .expect("at reference"),
                    law.absorption_at_frequency(reference * 4.0)
                        .expect("above reference"),
                    wave,
                    result,
                )
            });
        tracing::info_span!("assert").in_scope(|| {
            assert_eq!(loss_at_reference, ReciprocalLength::from_base(6.0));
            assert_eq!(
                loss_at_four_times_reference,
                ReciprocalLength::from_base(48.0)
            );
            let error = failure.expect_err("a NaN frequency must be rejected");
            assert!(matches!(
                error,
                KwaversError::InvalidInput(message)
                    if message == "Frequency must be finite and nonnegative"
            ));
            assert!(untouched
                .iter()
                .all(|value| *value == Complex::new(2.0, -1.0)));
        });
    });
}

#[test]
fn range_safe_typed_power_law() {
    let p = |e: i32| {
        if e >= -1022 {
            f64::from_bits(((e + 1023) as u64) << 52)
        } else {
            f64::from_bits(1_u64 << (e + 1074))
        }
    };
    let cases: [(f64, f64, f64, f64, f64); 17] = [
        (p(-1022), 1e6, 2e6, 1024.0, 4.0),
        (p(1023), 1e6, 5e5, 1075.0, p(-52)),
        (1.0, p(-1022), p(1022), 0.5, p(1022)),
        (1.0, p(1022), p(-1022), 0.5, p(-1022)),
        (p(1023), p(1023), 3.0 * p(-52), 1.0, 3.0 * p(-52)),
        (p(-1022), 1.0, 0.5, 52.0, p(-1074)),
        (p(-1022), 1.0, 0.5, 53.0, 0.0),
        (3.0 * p(-1022), 1.0, 0.5, 53.0, 2.0 * p(-1074)),
        (p(-1022), 1.0, 0.5, 54.0, 0.0),
        (f64::MAX, 1.0, 1.0, 1.0, f64::MAX),
        (0.125, 1e6, 2e6, 2.0, 0.5),
        (1.0, 1.0, 0.0, 0.0, 1.0),
        (1.0, 1.0, 0.0, 1.0, 0.0),
        (0.0, p(-1022), p(1022), 2.0, 0.0),
        (p(-1074), 1.0, 0.5, 1.0, 0.0),
        (3.0 * p(-1074), 1.0, 0.5, 1.0, 2.0 * p(-1074)),
        (f64::MAX, p(-1074), p(-1074), 0.0, f64::MAX),
    ];
    for (a, f_ref, f, y, expected) in cases {
        let law = PowerLawAbsorption::new(
            ReciprocalLength::from_base(a),
            Frequency::from_base(f_ref),
            Dimensionless::from_base(y),
            false,
        )
        .expect("valid law");
        let got = law
            .absorption_at_frequency(Frequency::from_base(f))
            .expect("representable loss")
            .into_base();
        assert_eq!(got.to_bits(), expected.to_bits(), "{a} {f_ref} {f} {y}");
    }
    let law = PowerLawAbsorption::new(
        ReciprocalLength::from_base(p(1023)),
        Frequency::from_base(1.0),
        Dimensionless::from_base(1.0),
        false,
    )
    .expect("valid law");
    assert!(law
        .absorption_at_frequency(Frequency::from_base(2.0))
        .is_err());
}

#[test]
fn typed_power_law_preserves_the_invalid_frequency_policy() {
    let law = PowerLawAbsorption::new(
        ReciprocalLength::from_base(0.0),
        Frequency::from_base(1.0),
        Dimensionless::from_base(0.0),
        false,
    )
    .expect("valid law");
    for f in [-1.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        let result = law.absorption_at_frequency(Frequency::from_base(f));
        assert!(matches!(
            result,
            Err(KwaversError::InvalidInput(message))
                if message == "Frequency must be finite and nonnegative"
        ));
    }
}

#[test]
fn range_safe_scalar_power_law() {
    let min = f64::from_bits(1);
    let huge = f64::from_bits(2046_u64 << 52);
    let near_one = f64::from_bits(1.0_f64.to_bits() - 1);
    let cases: [(f64, f64); 8] = [
        (
            power_law_db_cm_to_np_m(0.0625, 1024.0, 2e6),
            1.293_544_191_909_907_3e308,
        ),
        (
            power_law_db_cm_to_np_m(huge, 4.0, 5e5),
            6.467_720_959_549_536e307,
        ),
        (
            np_m_to_power_law_db_cm(f64::MIN_POSITIVE, 5e5, 1024.0),
            0.347_435_585_522_601_5,
        ),
        (
            power_law_db_cm_to_np_omega_m(huge, 48.0),
            5.037_761_187_002_514e-18,
        ),
        (
            np_omega_m_to_power_law_db_cm(f64::MIN_POSITIVE, 48.0),
            3.970_017_485_465_616_6e17,
        ),
        (
            angular_frequency_prefactor(
                ReciprocalLength::from_base(huge),
                Frequency::from_base(huge),
                Dimensionless::from_base(1.0),
            ),
            0.159_154_943_091_895_35,
        ),
        (
            angular_frequency_prefactor(
                ReciprocalLength::from_base(min),
                Frequency::from_base(min),
                Dimensionless::from_base(1.0),
            ),
            0.159_154_943_091_895_35,
        ),
        (
            PowerLawAbsorption::new(
                ReciprocalLength::from_base(1.0),
                Frequency::from_base(near_one),
                Dimensionless::from_base(4_503_599_627_370_496.0),
                false,
            )
            .expect("valid law")
            .absorption_at_frequency(Frequency::from_base(1.0))
            .expect("finite")
            .into_base(),
            1.648_721_270_700_128_2,
        ),
    ];
    for (got, expected) in cases {
        assert!(got.is_finite());
        assert!(
            got.to_bits().abs_diff(expected.to_bits()) <= 8,
            "got {got}, expected {expected}"
        );
    }
    assert_eq!(
        reference_loss_from_decibels_per_centimetre(min)
            .into_base()
            .to_bits(),
        12
    );
    assert_eq!(db_per_cm_mhz_to_np_per_m_mhz(min).to_bits(), 12);
    assert_eq!(power_law_db_cm_to_np_m(min, 1.0, 1e6).to_bits(), 12);
    assert_eq!(power_law_db_cm_to_np_m(1.0, 0.0, 0.0), 0.0);
    assert_eq!(np_m_to_power_law_db_cm(0.0, 5e5, 1024.0), 0.0);
    assert_eq!(np_omega_m_to_power_law_db_cm(0.0, 48.0), 0.0);
    assert_eq!(
        power_law_db_cm_to_np_m_hz(1.0, 1.5),
        power_law_db_cm_to_np_m(1.0, 1.5, 1.0)
    );
}

#[test]
#[ignore = "manual release-mode timing on a quiet host; not a CI wall-clock assertion"]
fn benchmark_range_safe_typed_power_law() {
    use std::{hint::black_box, time::Instant};

    fn legacy(law: &PowerLawAbsorption, frequency: Frequency) -> KwaversResult<ReciprocalLength> {
        if !frequency.as_base().is_finite() || frequency.into_base() < 0.0 {
            return Err(KwaversError::InvalidInput(
                "Frequency must be finite and nonnegative".into(),
            ));
        }
        let ratio = frequency / law.reference_frequency;
        let loss = if law.reference_loss.into_base() == 0.0 {
            law.reference_loss
        } else {
            law.reference_loss * ratio.into_base().powf(law.exponent.into_base())
        };
        if !loss.as_base().is_finite() {
            return Err(KwaversError::InvalidInput(
                "Power-law attenuation exceeds the scalar range".into(),
            ));
        }
        Ok(loss)
    }

    fn sample(
        law: &PowerLawAbsorption,
        frequencies: &[Frequency],
        evaluate: impl Fn(&PowerLawAbsorption, Frequency) -> KwaversResult<ReciprocalLength>,
    ) -> f64 {
        let start = Instant::now();
        let mut sum = 0.0;
        for _ in 0..512 {
            let law = black_box(law);
            for &frequency in black_box(frequencies) {
                sum += evaluate(law, frequency).expect("finite").into_base();
            }
        }
        black_box(sum);
        start.elapsed().as_secs_f64() * 1e9 / (frequencies.len() as f64 * 512.0)
    }

    let law = PowerLawAbsorption::new(
        ReciprocalLength::from_base(0.75),
        Frequency::from_base(1e6),
        Dimensionless::from_base(1.5),
        false,
    )
    .expect("valid law");
    let inputs: Vec<_> = (0..4096)
        .map(|i| Frequency::from_base(1e5 + f64::from(i % 997) * 23_000.0))
        .collect();
    let mut timings = [Vec::new(), Vec::new()];
    for trial in 0..19 {
        for path in [trial % 2, 1 - trial % 2] {
            let ns = if path == 0 {
                sample(&law, &inputs, legacy)
            } else {
                sample(&law, &inputs, PowerLawAbsorption::absorption_at_frequency)
            };
            if trial >= 4 {
                timings[path].push(ns);
            }
        }
    }
    let [legacy, range_safe] = timings.map(|mut ns| {
        ns.sort_by(f64::total_cmp);
        ns[ns.len() / 2]
    });
    let percent = 100.0 * (range_safe / legacy - 1.0);
    eprintln!("median ns/eval: legacy={legacy:.3} range_safe={range_safe:.3} ({percent:+.2}%)");
}

#[test]
fn dispersion_preserves_range_and_exact_tangent_cases() {
    let eval = |a: f64, f: f64, y: f64, speed: f64| {
        PowerLawAbsorption::new(
            ReciprocalLength::from_base(a),
            Frequency::from_base(f),
            Dimensionless::from_base(y),
            true,
        )
        .expect("valid law")
        .phase_velocity(Frequency::from_base(f), Velocity::from_base(speed))
        .map(|v| v.into_base())
    };
    let large = f64::from_bits(2045_u64 << 52);
    let huge = f64::from_bits(2046_u64 << 52);
    // Independent high-precision references using mathematical pi.
    let cases: [(f64, f64, f64, f64, f64); 6] = [
        (large, large, 0.5, 4.0, 2.444_061_881_406_629),
        (large, 1.0, 0.5, huge, 1.398_055_137_516_183_7e-307),
        (1e18, 1.0, 2.0, 1.0, 1.0),
        (1.0, f64::from_bits(1), f64::from_bits(1), 1.0, 0.8),
        (1e18, 1.0, 9_007_199_254_740_992.0, 1.0, 1.0),
        (
            11.078_217_365_901_455,
            1.573_872_931_380_995_2,
            1.5,
            0.892_646_799_679_043_1,
            1.046_149_933_813_481_2e16,
        ),
    ];
    for (a, f, y, speed, expected) in cases {
        let got = eval(a, f, y, speed).expect("finite positive phase velocity");
        assert!(
            (got / expected - 1.0).abs() < 2e-14,
            "{a} {f} {y} {speed}: {got} != {expected}"
        );
    }
    assert!(eval(1.0, 1.0, 1.0, 1.0).is_err());
    assert!(eval(10.0, 1.0, 1.5, 1.0).is_err());
}

#[test]
fn dispersion_tangent_reduces_periods_and_respects_poles() {
    use eunomia::scaled_power::tan_pi_half as dispersion_tangent;
    assert_eq!(dispersion_tangent(0.0), Some(0.0));
    assert_eq!(dispersion_tangent(0.5), Some(1.0));
    assert_eq!(dispersion_tangent(1.0), None);
    assert_eq!(dispersion_tangent(1.5), Some(-1.0));
    assert_eq!(dispersion_tangent(2.0), Some(0.0));
    assert_eq!(dispersion_tangent(1e12 + 0.5), Some(1.0));
    let one = 1.0_f64.to_bits();
    let below = dispersion_tangent(f64::from_bits(one - 1)).expect("below pole");
    let above = dispersion_tangent(f64::from_bits(one + 1)).expect("above pole");
    assert!(below > 0.0 && above < 0.0);
    assert!((below / -above - 2.0).abs() < 1e-14);
}

#[test]
fn dispersion_preserves_unrepresentable_attenuation() {
    let min = f64::from_bits(1);
    let normal = f64::MIN_POSITIVE;
    let large = f64::from_bits(2045_u64 << 52);
    let huge = f64::from_bits(2046_u64 << 52);
    let cases: [(f64, f64, f64, f64, f64); 2] = [
        (huge, normal, large, 1.0, 6.990_275_687_580_919e-308),
        (normal, 1.0, min, huge, 6.276_647_879_697_477e146),
    ];
    for (a, reference, f, speed, expected) in cases {
        let law = PowerLawAbsorption::new(
            ReciprocalLength::from_base(a),
            Frequency::from_base(reference),
            Dimensionless::from_base(0.5),
            true,
        )
        .expect("valid law");
        let got = law
            .phase_velocity(Frequency::from_base(f), Velocity::from_base(speed))
            .expect("representable phase velocity")
            .into_base();
        assert!(got.to_bits().abs_diff(expected.to_bits()) <= 4);
    }
    // Dispersion disabled is independent of standalone attenuation range.
    let law = PowerLawAbsorption::new(
        ReciprocalLength::from_base(huge),
        Frequency::from_base(normal),
        Dimensionless::from_base(0.5),
        false,
    )
    .expect("valid law");
    assert_eq!(
        law.phase_velocity(Frequency::from_base(large), Velocity::from_base(1.0))
            .expect("dispersion disabled"),
        Velocity::from_base(1.0)
    );
    assert!(law
        .phase_velocity(Frequency::from_base(f64::NAN), Velocity::from_base(1.0))
        .is_err());
}

#[test]
fn dispersion_matches_independent_physical_oracle() {
    // Generated by independent 250-digit mpmath, seed 1676, including
    // adjacent physical singularities, wide binary64 exponent ranges,
    // and exact subnormal rounding. Columns: a, ref, f, y, c0, result
    // bits, then a cancellation-sensitive tolerance flag.
    let mut count = 0;
    for line in include_str!("phase_oracle.csv").lines() {
        let mut fields = line.split(',');
        let bits: [u64; 6] = core::array::from_fn(|_| {
            let value = fields.next().expect("fixture field");
            u64::from_str_radix(value.strip_prefix("0x").expect("hex"), 16).expect("valid bits")
        });
        let cancellation = fields.next().expect("tolerance flag") == "1";
        let [a, reference, f, y, speed, expected] = bits;
        let law = PowerLawAbsorption::new(
            ReciprocalLength::from_base(f64::from_bits(a)),
            Frequency::from_base(f64::from_bits(reference)),
            Dimensionless::from_base(f64::from_bits(y)),
            true,
        )
        .expect("valid law");
        let got = law.phase_velocity(
            Frequency::from_base(f64::from_bits(f)),
            Velocity::from_base(f64::from_bits(speed)),
        );
        if expected == u64::MAX || expected == 0 {
            assert!(
                got.is_err(),
                "nonpositive or unrepresentable result: {line}"
            );
        } else {
            let got = got.expect("positive finite phase").into_base();
            if cancellation {
                assert!(
                    (got / f64::from_bits(expected) - 1.0).abs() <= 3e-14,
                    "cancellation fixture {line}: {got}"
                );
            } else {
                assert!(
                    got.to_bits().abs_diff(expected) <= 16,
                    "range fixture {line}: {got}"
                );
            }
        }
        count += 1;
    }
    assert_eq!(count, 48);
}

#[test]
#[ignore = "manual release-mode timing on a quiet host"]
fn benchmark_range_safe_phase_velocity() {
    use std::{hint::black_box, time::Instant};

    fn legacy(
        law: &PowerLawAbsorption,
        frequency: Frequency,
        c0: Velocity,
    ) -> KwaversResult<Velocity> {
        let speed = c0.into_base();
        let f = frequency.into_base();
        if !speed.is_finite() || speed <= 0.0 || !f.is_finite() || f < 0.0 {
            return Err(KwaversError::InvalidInput("invalid fixture".into()));
        }
        let a = law.reference_loss.into_base();
        let y = law.exponent.into_base();
        let loss = if a == 0.0 {
            a
        } else {
            a * (f / law.reference_frequency.into_base()).powf(y)
        };
        if !loss.is_finite() {
            return Err(KwaversError::InvalidInput("invalid loss".into()));
        }
        if !law.dispersion_correction || f == 0.0 || loss == 0.0 {
            return Ok(c0);
        }
        if y % 2.0 == 1.0 {
            return Err(KwaversError::InvalidInput("singular exponent".into()));
        }
        let tangent = (std::f64::consts::FRAC_PI_2 * y).tan();
        let correction = speed * loss / (f * TWO_PI);
        let result = speed / (1.0 + correction * tangent);
        if result.is_finite() && result > 0.0 {
            Ok(Velocity::from_base(result))
        } else {
            Err(KwaversError::InvalidInput("invalid phase velocity".into()))
        }
    }

    fn sample(
        law: &PowerLawAbsorption,
        frequencies: &[Frequency],
        speed: Velocity,
        evaluate: impl Fn(&PowerLawAbsorption, Frequency, Velocity) -> KwaversResult<Velocity>,
    ) -> f64 {
        let start = Instant::now();
        let mut sum = 0.0;
        for _ in 0..128 {
            let law = black_box(law);
            let speed = black_box(speed);
            for &f in black_box(frequencies) {
                sum += evaluate(law, f, speed).expect("finite phase").into_base();
            }
        }
        black_box(sum);
        start.elapsed().as_secs_f64() * 1e9 / (frequencies.len() as f64 * 128.0)
    }

    let law = PowerLawAbsorption::new(
        ReciprocalLength::from_base(0.75),
        Frequency::from_base(1e6),
        Dimensionless::from_base(1.1),
        true,
    )
    .expect("valid law");
    let speed = Velocity::from_base(1500.0);
    let inputs: Vec<_> = (0..4096)
        .map(|i| Frequency::from_base(1e5 + f64::from(i % 997) * 23_000.0))
        .collect();
    for &f in &inputs {
        let old = legacy(&law, f, speed).expect("legacy").into_base();
        let new = law.phase_velocity(f, speed).expect("candidate").into_base();
        assert!((new / old - 1.0).abs() <= 16.0 * f64::EPSILON);
    }
    let mut times = [[0.0; 15]; 2];
    for trial in 0..19 {
        for path in [trial % 2, 1 - trial % 2] {
            let ns = if path == 0 {
                sample(&law, &inputs, speed, legacy)
            } else {
                sample(&law, &inputs, speed, PowerLawAbsorption::phase_velocity)
            };
            if trial >= 4 {
                times[path][trial - 4] = ns;
            }
        }
    }
    let [legacy, range_safe] = times.map(|mut ns| {
        ns.sort_by(f64::total_cmp);
        ns[7]
    });
    let percent = 100.0 * (range_safe / legacy - 1.0);
    eprintln!(
        "phase median ns/eval: legacy={legacy:.3} range_safe={range_safe:.3} ({percent:+.2}%)"
    );
}
