//! Same public four-tile workload for the predecessor and the candidate.
//! Only the candidate names the previously implicit sine-following dwell.
use kwavers_driver::{
    find_pulser, DriverManifest, EnergyBudgetInputs, LevelChoice, ResistorPackage,
    TileStimulationProfile, VoltageDerating,
};
use std::hint::black_box;

#[cfg(feature = "meter")]
#[global_allocator]
static ALLOC: &stats_alloc::StatsAlloc<std::alloc::System> = &stats_alloc::INSTRUMENTED_SYSTEM;

fn main() {
    let manifest = DriverManifest {
        hv_board: "synthetic".into(),
        tx_connector: "J2".into(),
        tx_nets: (0..96).map(|i| format!("TX_{i}")).collect(),
        programming: "4 x 24".into(),
        aperture_m: 0.027,
        frequency_hz: 2e6,
        sound_speed_m_s: 1540.0,
        focal_m: 0.01,
        timing_step_s: 5e-9,
        stimulation: None,
        tile_profiles: (0..4)
            .map(|i| {
                let prf = 1000.0 + 50.0 * f64::from(i);
                TileStimulationProfile::from_article_with(prf, 0., 0., 25e-6)
            })
            .collect(),
    };
    for part in ["HV7355K6-G", "STHVUP32"] {
        let inputs = EnergyBudgetInputs {
            c_load_f: 50e-12,
            pulser: find_pulser(part).unwrap(),
            r_series_ohm: 56.0,
            drive: LevelChoice::LowestLoss,
            #[cfg(feature = "waveform")]
            dwell: kwavers_driver::DwellPattern::SineFollowing,
            voltage_derating: VoltageDerating::NONE,
            ampacity_headroom_a: 8.0,
            damping_footprint: ResistorPackage::Smd2512,
        };
        let run = || {
            let board = black_box(&manifest);
            black_box(board.validate_v2_energy_budget(black_box(inputs)).unwrap());
        };
        for _ in 0..1000 {
            run();
        }
        #[cfg(feature = "meter")]
        {
            let region = stats_alloc::Region::new(ALLOC);
            run();
            let delta = region.change();
            assert_eq!(delta.reallocations, 0);
            assert_eq!(delta.allocations, delta.deallocations);
            println!("{part} {} {}", delta.allocations, delta.bytes_allocated);
        }
        #[cfg(not(feature = "meter"))]
        {
            let start = std::time::Instant::now();
            for _ in 0..100_000 {
                run();
            }
            println!("{part} {}", start.elapsed().as_nanos() as f64 / 100_000.);
        }
    }
}
