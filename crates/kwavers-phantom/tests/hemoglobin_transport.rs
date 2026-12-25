//! The blood preset uses 2.3 mM haemoglobin tetramers.
use kwavers_phantom::properties::{compute_blood_properties, compute_tumor_properties};

#[test]
fn blood_and_tumor_apply_absorption_once() {
    for (nm, oxy, deoxy) in [
        (532.0, 43_876.0, 40_584.0),
        (760.0, 586.0, 1548.52),
        (800.0, 816.0, 761.72),
        (980.0, 1128.0, 359.656),
    ] {
        for saturation in [0.0, 0.7, 1.0] {
            let eps = oxy * saturation + deoxy * (1.0 - saturation);
            // 10 μm path in metres, 0.001 cm in the OMLC absorbance formula.
            let transmission = 10.0_f64.powf(-eps * 0.0023 * 0.001);
            let expected = -transmission.ln() / 1e-5;
            let blood = compute_blood_properties(nm, saturation).unwrap();
            let tumor = compute_tumor_properties(nm, saturation).unwrap();
            assert!((blood.absorption_coefficient() - expected).abs() < 1e-10);
            assert!((tumor.absorption_coefficient() - (0.1 * expected + 50.0)).abs() < 1e-10);
            assert!((blood.scattering_coefficient() - 20_000.0).abs() < 1e-10);
            assert!((tumor.scattering_coefficient() - 12_000.0).abs() < 1e-10);
        }
    }
}
