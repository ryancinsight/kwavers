//! Synthetic OpenSDT-style target sweep for the hosted release comparison.
//! Copy into kwavers-solver/examples as in pstd-qualification.yml.
use aequitas::systems::si::quantities::{Dimensionless, ReciprocalLength};
use kwavers_boundary::CPMLConfig;
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_solver::forward::pstd::config::{BoundaryConfig, PSTDConfig, PowerLawDispersion};
use kwavers_solver::forward::pstd::PSTDSolver;
use kwavers_source::{GridSource, SourceMode};
use leto::{Array2, Array3};
use mnemosyne::counting::{measure, CountingAllocator};
use mnemosyne::Mnemosyne;
use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

#[global_allocator]
static GLOBAL: CountingAllocator<Mnemosyne> = CountingAllocator::new(Mnemosyne);

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let reuse = args[2] == "reuse";
    let mut out = BufWriter::new(std::fs::File::create(&args[3]).unwrap());
    let grid = Grid::new(n, n, n, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new_acoustic_only(n, n, n, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    medium.absorption.fill(ReciprocalLength::from_base(4.0));
    medium.alpha_power.fill(Dimensionless::from_base(1.1));
    for x in 8..11 {
        for y in 0..n {
            for z in 0..n {
                let pos = [x, y, z];
                medium.sound_speed[pos] = 2450.0;
                medium.density[pos] = 1800.0;
                medium
                    .absorption
                    .set(pos, ReciprocalLength::from_base(45.0));
                medium.alpha_power.set(pos, Dimensionless::from_base(1.5));
            }
        }
    }
    let mut sensors = Array3::from_elem([n; 3], false);
    for x in 5..n - 5 {
        sensors[[x, n / 2, n / 2]] = true;
    }
    let mut cfg = PSTDConfig {
        dt: 1e-7,
        boundary: BoundaryConfig::CPML(CPMLConfig::with_thickness(4)),
        sensor_mask: Some(sensors),
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: None,
            alpha_power: 1.1,
        },
        power_law_dispersion: PowerLawDispersion::Omitted,
        ..Default::default()
    };

    let mut live: Option<PSTDSolver> = None;
    let mut setup = Duration::ZERO;
    let mut total = Duration::ZERO;
    let mut bytes = 0_u128;
    let mut allocations = 0_u128;
    for target in 0..8 {
        cfg.nt = [72, 72, 84, 72][target % 4];
        // Same planar aperture, different phase delays per target. The short
        // pulse includes a zero then ends, so the tail must propagate freely.
        let mut mask = Array3::zeros([n; 3]);
        let mut signal = Array2::zeros([25, 47]);
        let mut row = 0;
        for z in n / 2 - 2..=n / 2 + 2 {
            for y in n / 2 - 2..=n / 2 + 2 {
                mask[[5, y, z]] = 1.0;
                let dy = y as f64 - (n / 2 + target % 4) as f64;
                let dz = z as f64 - (n / 2 + target / 4) as f64;
                let distance = (dy * dy + dz * dz + 100.0).sqrt();
                for t in 0..46 {
                    let phase =
                        std::f64::consts::TAU * 220e3 * (t as f64 * cfg.dt + distance / 1.5e6);
                    signal[[row, t]] = phase.sin();
                }
                row += 1;
            }
        }
        let source = GridSource {
            p_mask: Some(mask),
            p_signal: Some(signal),
            p_mode: SourceMode::Additive,
            ..Default::default()
        };
        let start = Instant::now();
        let ((), delta) = measure(|| {
            if let Some(solver) = &mut live {
                solver.reset_for_source(source, cfg.nt).unwrap();
            } else {
                live = Some(PSTDSolver::new(cfg.clone(), grid.clone(), &medium, source).unwrap());
            }
        });
        setup += start.elapsed();
        bytes += delta.bytes_allocated as u128;
        allocations += delta.allocations as u128;
        let solver = live.as_mut().unwrap();
        for _ in 0..cfg.nt {
            solver.step_forward().unwrap();
        }
        total += start.elapsed();
        let trace = solver.recorded_pressure_view().unwrap();
        assert_eq!(trace.shape(), [n - 10, cfg.nt]);
        // Row 10 is x=15 mm, across the layer from the x=5 mm aperture.
        assert!((0..cfg.nt).any(|t| trace[[10, t]].abs() > 1e-8));
        for value in solver.fields.p.iter().chain(trace.iter()) {
            assert!(value.is_finite());
            out.write_all(&value.to_le_bytes()).unwrap();
        }
        // Never keep two fresh solvers alive at once. Exclude output IO and
        // include teardown for both paths in total solve time.
        if !reuse || target == 7 {
            let drop_start = Instant::now();
            drop(live.take());
            total += drop_start.elapsed();
        }
    }
    out.flush().unwrap();
    println!(
        "PSTD {} {} {bytes} {allocations}",
        setup.as_nanos(),
        total.as_nanos()
    );
}
