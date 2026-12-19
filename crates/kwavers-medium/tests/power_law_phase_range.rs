//! Independent reference fixtures for issue #1676.
use aequitas::systems::si::quantities::{Dimensionless, Frequency, ReciprocalLength, Velocity};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_medium::absorption::PowerLawAbsorption;

fn law(loss: f64, reference: f64, y: f64, enabled: bool) -> PowerLawAbsorption {
    PowerLawAbsorption::new(
        ReciprocalLength::from_base(loss),
        Frequency::from_base(reference),
        Dimensionless::from_base(y),
        enabled,
    )
    .expect("valid law")
}

fn evaluate(c: f64, loss: f64, f: f64, y: f64) -> f64 {
    law(loss, f, y, true)
        .phase_velocity(Frequency::from_base(f), Velocity::from_base(c))
        .expect("finite positive reference")
        .into_base()
}

fn power(e: i32) -> f64 {
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << (e + 1074))
    }
}

#[test]
fn overflowing_products_and_exact_even_exponents() {
    // Python fractions.Fraction over binary64 factors; half-integer
    // tangent is exact, TWO_PI is the canonical rounded constant.
    assert_eq!(
        evaluate(4.0, power(1022), power(1022), 0.5).to_bits(),
        0x4003_8d70_50d0_5568
    );
    for y in [0.0, 2.0, 4.0, power(53), f64::MAX] {
        assert_eq!(evaluate(1.0, 1e18, 1.0, y), 1.0);
    }
    // Even the correction itself overflows here; the final speed is normal.
    assert_eq!(
        evaluate(power(1023), power(1022), 1.0, 0.5).to_bits(),
        0x0039_21fb_5444_2d18
    );
}

#[test]
fn exact_sign_at_cancellation_and_adjacent_frequency() {
    let c = 0.892_646_799_679_043_1;
    let loss = 11.078_217_365_901_455;
    let f = 1.573_872_931_380_995_2_f64;
    let below = f64::from_bits(f.to_bits() - 1);
    let above = f64::from_bits(f.to_bits() + 1);
    // The true-pi singularity differs: this is specifically the exact
    // rational contract over binary64 TWO_PI and the exact tangent -1.
    assert_eq!(evaluate(c, loss, f, 1.5).to_bits(), 0x4351_1b69_3484_0c0d);
    assert_eq!(evaluate(c, loss, above, 1.5), 4_762_642_456_508_743.0);
    assert!(law(loss, below, 1.5, true)
        .phase_velocity(Frequency::from_base(below), Velocity::from_base(c))
        .is_err());
    assert!(law(TWO_PI, 1.0, 1.5, true)
        .phase_velocity(Frequency::from_base(1.0), Velocity::from_base(1.0))
        .is_err());
}

#[test]
fn final_subnormal_rounding_and_tiny_exponent() {
    // Exact rational, not a tolerance comparison that accepts zero.
    for (e, bits) in [(-52, 3), (-51, 6), (-50, 13)] {
        assert_eq!(
            evaluate(power(1023), power(1023), power(e), 0.5).to_bits(),
            bits
        );
    }
    // tan(pi*y/2) cannot be stored with sufficient relative accuracy.
    // Keep y as a separate dyadic factor.
    assert_eq!(
        evaluate(power(1023), power(1023), power(-1022), power(-1074)).to_bits(),
        0x0360_0000_0000_0000
    );
    assert!(law(power(1023), power(-1074), 0.5, true)
        .phase_velocity(
            Frequency::from_base(power(-1074)),
            Velocity::from_base(power(1023))
        )
        .is_err());
    assert!(law(6.0, power(1023), 1.5, true)
        .phase_velocity(
            Frequency::from_base(power(1023)),
            Velocity::from_base(power(1023))
        )
        .is_err());
}

#[test]
fn ordinary_and_adjacent_pole_reference() {
    // mpmath 100 decimal digits, true pi, exact binary64 input values.
    let cases = [
        (1500.0, 5.75, 1e6, 1e6, 1.1, 1_513.114_097_208_836),
        (1540.0, 3.0, 2e6, 1e6, 1.5, 1_541.603_059_597_670_4),
        (1500.0, 1.0, 0.5e6, 1e6, 0.4, 1_499.605_753_790_124_5),
        (1500.0, 1.0, 1e6, 1e6, 2.5, 1_499.641_986_847_387_7),
        (
            1.0,
            1e-16,
            1.0,
            1.0,
            f64::from_bits(3.0_f64.to_bits() - 1),
            0.977_693_433_278_294_7,
        ),
        (
            1.0,
            1e-16,
            1.0,
            1.0,
            f64::from_bits(3.0_f64.to_bits() + 1),
            1.023_348_203_227_979,
        ),
    ];
    for (c, loss, f, reference, y, expected) in cases {
        let got = law(loss, reference, y, true)
            .phase_velocity(Frequency::from_base(f), Velocity::from_base(c))
            .expect("positive reference")
            .into_base();
        assert!(
            (got - expected).abs() <= 8.0 * f64::EPSILON * expected.abs(),
            "{got} != {expected}"
        );
    }
}

#[test]
fn validation_and_existing_bypasses() {
    let f = Frequency::from_base(1.0);
    let c = Velocity::from_base(1.0);
    for loss in [1.0, 0.0] {
        assert!(PowerLawAbsorption::new(
            ReciprocalLength::from_base(loss),
            Frequency::from_base(1.0),
            Dimensionless::from_base(1.0),
            true,
        )
        .is_err());
    }
    assert_eq!(
        law(1.0, 1.0, 1.0, false)
            .phase_velocity(f, c)
            .expect("disabled"),
        c
    );
    for y in [3.0, power(52) + 1.0] {
        assert!(law(1.0, 1.0, y, true).phase_velocity(f, c).is_err());
        assert_eq!(
            law(0.0, 1.0, y, true)
                .phase_velocity(f, c)
                .expect("lossless"),
            c
        );
        assert_eq!(
            law(1.0, 1.0, y, false)
                .phase_velocity(f, c)
                .expect("disabled"),
            c
        );
        assert_eq!(
            law(1.0, 1.0, y, true)
                .phase_velocity(Frequency::from_base(0.0), c)
                .expect("DC"),
            c
        );
    }
    for invalid in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(law(1.0, 1.0, 2.0, true)
            .phase_velocity(Frequency::from_base(invalid), c)
            .is_err());
    }
    for invalid in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
        assert!(law(1.0, 1.0, 2.0, true)
            .phase_velocity(f, Velocity::from_base(invalid))
            .is_err());
    }
}

#[test]
#[ignore = "explicit release-mode performance measurement"]
fn paired_ordinary_benchmark() {
    use std::hint::black_box;
    use std::time::Instant;

    // Both paths use the same validated public attenuation evaluation and
    // typed inputs. Baseline reproduces the previous phase arithmetic.
    let inputs = [0.4, 0.5, 1.1, 1.3, 1.5].map(|y| (law(5.75, 1e6, y, true), y));
    let c = Velocity::from_base(1500.0);
    let n = 500_000;
    let run = |candidate: bool| {
        let start = Instant::now();
        for i in 0..n {
            let (law, y) = black_box(inputs[i % inputs.len()]);
            let f = black_box(Frequency::from_base(
                0.5e6 + f64::from((i % 101) as u32) * 10_000.0,
            ));
            let c = black_box(c);
            let result = if candidate {
                law.phase_velocity(f, c).expect("ordinary phase")
            } else {
                assert!(c.into_base().is_finite() && c.into_base() > 0.0);
                let loss = law.absorption_at_frequency(f).expect("ordinary loss");
                let value = if f.into_base() == 0.0 || loss.into_base() == 0.0 {
                    c
                } else {
                    assert_ne!(y % 2.0, 1.0);
                    c / (1.0
                        + (c * loss / (f * TWO_PI)).into_base()
                            * (std::f64::consts::FRAC_PI_2 * y).tan())
                };
                assert!(value.into_base().is_finite() && value.into_base() > 0.0);
                value
            };
            black_box(result);
        }
        start.elapsed().as_secs_f64() * 1e9 / n as f64
    };
    let _ = (run(false), run(true));
    let mut old = [0.0; 9];
    let mut new = [0.0; 9];
    for i in 0..9 {
        if i % 2 == 0 {
            old[i] = run(false);
            new[i] = run(true);
        } else {
            new[i] = run(true);
            old[i] = run(false);
        }
    }
    old.sort_by(f64::total_cmp);
    new.sort_by(f64::total_cmp);
    eprintln!(
        "median ns/eval: baseline={:.3}, candidate={:.3}, ratio={:.4}",
        old[4],
        new[4],
        new[4] / old[4]
    );
}
