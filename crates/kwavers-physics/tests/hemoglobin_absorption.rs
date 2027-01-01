//! Absolute OMLC oracles, independent of the spectra used to perform the fit.
use aequitas::systems::si::{
    quantities::{Dimensionless, EnergyPerArea, Length, ReciprocalLength},
    units::PerMeter,
};
use hyperion::{
    coefficient::{hemoglobin_absorption, Absorption, InteractionCoefficient},
    quantity::{EnergyFluence, PathLength},
    transport::absorbed_energy_density,
};
use kwavers_physics::{
    analytical::photoacoustics::{
        hb_molar_absorption, hbo2_molar_absorption, pa_sphere_pressure_signal,
        spectroscopic_unmixing_lstsq,
    },
    photoacoustics::{compensate_fluence, pressure_from_absorbed_energy, pressure_from_fluence},
};
use mnemosyne::counting::{measure, CountingAllocator};
use std::{alloc::System, hint::black_box, time::Instant};

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * expected.abs(),
        "{actual} vs {expected}"
    );
}

#[test]
fn prahl_decadic_to_natural_and_fractional_wavelengths() {
    // OMLC summary.html reports decadic cm⁻¹/M. Use base-10 transmission
    // through a 1 cm cuvette at 1 mM as an independent unit and log-base test.
    let nm = [800.0, 650.0, 1000.0, 760.5, 980.0, 800.0];
    for (values, raw) in [
        (
            hbo2_molar_absorption(&nm),
            [816.0, 368.0, 1024.0, 589.0, 1128.0, 816.0],
        ),
        (
            hb_molar_absorption(&nm),
            [761.72, 3750.12, 206.784, 1538.5, 359.656, 761.72],
        ),
    ] {
        assert_eq!(values.len(), nm.len());
        for (k, eps) in values.iter().zip(raw) {
            close((-k * 0.001 * 0.01).exp(), 10.0_f64.powf(-eps * 0.001));
        }
    }
}

#[test]
fn edge_behavior_is_elementwise() {
    for lookup in [hbo2_molar_absorption, hb_molar_absorption] {
        assert!(lookup(&[]).is_empty());
        let got = lookup(&[
            532.0,
            650.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1000.0,
            1064.0,
        ]);
        close(got[0], got[1]);
        assert!(got[2..5].iter().all(|x| x.is_nan()));
        close(got[5], got[6]);
    }
}

#[test]
fn absorption_drives_transport_and_pressure_exactly_once() {
    let mu = hbo2_molar_absorption(&[800.0])[0] * 0.001;
    close(mu, 187.890_943_588_314_13);
    let absorption =
        InteractionCoefficient::<_, Absorption>::new(ReciprocalLength::from_base(mu)).unwrap();
    let path = PathLength::new(Length::from_base(0.01)).unwrap();
    let transmission = absorption
        .optical_depth(path)
        .unwrap()
        .transmission()
        .into_quantity()
        .into_base();
    close(transmission, 10.0_f64.powf(-0.816));
    let gamma = Dimensionless::from_base(0.15);
    let fluence = EnergyPerArea::from_base(20.0);
    let pulse = EnergyFluence::new(fluence).unwrap();
    let energy = absorbed_energy_density(absorption, pulse)
        .unwrap()
        .into_quantity();
    let p = pressure_from_fluence(gamma, *absorption.quantity(), fluence).into_base();
    close(p, 563.672_830_764_942_4);
    close(pressure_from_absorbed_energy(gamma, energy).into_base(), p);
    close(
        compensate_fluence(p, 0.15, pulse)
            .unwrap()
            .in_unit::<PerMeter>(),
        mu,
    );
    let wave = pa_sphere_pressure_signal(&[9.5e-6, 10.5e-6], 0.0015, 0.15, mu, 1500.0, 0.015, p);
    close(wave[0], 28.183_641_538_247_12);
    close(wave[1], -28.183_641_538_247_12);
}

#[test]
fn absolute_concentrations_from_independent_measurements() {
    let nm = [760.0, 800.0, 850.0];
    let oxy = hbo2_molar_absorption(&nm);
    let deoxy = hb_molar_absorption(&nm);
    // Independent decimal evaluation of -ln(T)/z for 1.4 and 0.6 mM.
    let mu = [
        402.840_025_121_419_9,
        368.282_828_045_765_25,
        436.568_291_563_596_7,
    ];
    let matrix: Vec<_> = (0..3).map(|i| vec![oxy[i], deoxy[i]]).collect();
    let fit = spectroscopic_unmixing_lstsq(&matrix, &mu);
    close(fit[0], 0.0014);
    close(fit[1], 0.0006);
    close(fit[0] / (fit[0] + fit[1]), 0.7);
    for (w, expected) in nm.into_iter().zip(mu) {
        use aequitas::systems::si::{
            quantities::{Length, MolarConcentration},
            units::{MolePerLiter, Nanometer},
        };
        close(
            hemoglobin_absorption(
                Length::from_unit::<Nanometer>(w),
                hyperion::coefficient::HemoglobinConcentrations {
                    oxy: MolarConcentration::from_unit::<MolePerLiter>(0.0014),
                    deoxy: MolarConcentration::from_unit::<MolePerLiter>(0.0006),
                },
            )
            .unwrap()
            .in_unit::<PerMeter>(),
            expected,
        );
    }
}

#[test]
fn short_spectra_match_the_bulk_path_bit_for_bit() {
    let mut nm = vec![
        650.0,
        760.5,
        850.0,
        f64::NEG_INFINITY,
        -f64::MAX,
        650.0_f64.next_down(),
    ];
    nm.extend((0..=1400).map(|i| 650.0 + f64::from(i) / 4.0));
    nm.extend([
        1000.0_f64.next_up(),
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
        650.0,
        760.5,
        850.0,
    ]);
    for lookup in [hbo2_molar_absorption, hb_molar_absorption] {
        let bulk = lookup(&nm);
        assert_eq!(bulk.len(), nm.len());
        for width in 1..=4 {
            for (input, expected) in nm.windows(width).zip(bulk.windows(width)) {
                let got = lookup(input);
                assert_eq!(got.len(), width);
                for (a, b) in got.iter().zip(expected) {
                    assert_eq!(a.to_bits(), b.to_bits(), "input {input:?}");
                }
            }
        }
    }
}

#[test]
fn only_the_return_vector_allocates() {
    for lookup in [hbo2_molar_absorption, hb_molar_absorption] {
        for n in [0, 1, 2, 3, 4, 5, 176, 65_536] {
            let nm = vec![760.5; n];
            let ((), delta) = measure(|| drop(black_box(lookup(black_box(&nm)))));
            assert_eq!(delta.allocations, usize::from(n != 0));
            assert_eq!(delta.reallocations, 0);
            assert_eq!(delta.bytes_allocated, 8 * n);
            assert_eq!(delta.bytes_retained(), 0);
        }
    }
}

#[test]
#[ignore = "release timing probe, compare on the same machine"]
fn spectrum_throughput() {
    for n in [1, 2, 3, 4, 5, 176, 4096, 65_536] {
        let nm: Vec<_> = match n {
            1 => vec![800.0],
            2 => vec![760.0, 850.0],
            3 => vec![760.5, 800.0, 850.0],
            _ => (0..n)
                .map(|i| 650.0 + ((i * 137) % 1401) as f64 / 4.0)
                .collect(),
        };
        let repeats = 1_048_576 / n;
        let mut timings = [0.0_f64; 11];
        for time in &mut timings {
            let start = Instant::now();
            for _ in 0..repeats {
                black_box(hbo2_molar_absorption(black_box(&nm)));
                black_box(hb_molar_absorption(black_box(&nm)));
            }
            *time = start.elapsed().as_secs_f64() * 1e9 / (2 * repeats * n) as f64;
        }
        timings.sort_by(f64::total_cmp);
        eprintln!("n={n} median={} ns/coefficient", timings[5]);
    }
}
