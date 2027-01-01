//! Rayleigh-Sommerfeld angular-spectrum solver dispatch.

use aequitas::systems::si::quantities::{Frequency, MassDensity, Velocity};
use aequitas::systems::si::units::{Hertz, KilogramPerCubicMeter, Meter, MeterPerSecond};
use kwavers_math::fft::Complex64;
use leto::Array2;

use super::frequency;
use crate::dispatch::shared::{next_pow2, validate_frequency_sampling};
use crate::types::{SimulationRunRequest, SimulationRunResult};
use kwavers_core::error::KwaversResult;
use kwavers_solver::analytical::transducer::{FNMConfig, FastNearfieldSolver};
use kwavers_transducer::transducers::rectangular::RectangularTransducer;

/// Run a Rayleigh-Sommerfeld angular-spectrum simulation.
///
/// # Errors
///
/// Returns an error for a missing transducer, an invalid drive frequency,
/// an under-resolved transverse grid, or a failure in the near-field solve.
///
/// # Panics
///
/// Panics if the requested simulation violates an internal solver or field
/// shape invariant during dispatch.
pub fn run(req: &SimulationRunRequest<'_>) -> KwaversResult<SimulationRunResult> {
    let sensors = frequency::sensors(req)?;
    let transducer = req.transducers_for_rs.first().ok_or_else(|| {
        kwavers_core::error::KwaversError::InvalidInput(
            "RayleighSommerfeld requires at least one transducer".into(),
        )
    })?;

    let c0 = kwavers_medium::reference_sound_speed(req.medium, req.grid)?;
    let rho0 = req
        .medium
        .density(req.grid.nx / 2, req.grid.ny / 2, req.grid.nz / 2)
        .into_base();
    let transducer_frequency_hz = transducer.frequency().in_unit::<Hertz>();
    let frequency = req
        .helmholtz
        .and_then(|config| config.frequency)
        .unwrap_or(transducer_frequency_hz);
    // The angular-spectrum FFT samples the transverse plane; depth is
    // supplied separately as an evaluation distance.
    let max_transverse_spacing = req.grid.dx.max(req.grid.dy);
    validate_frequency_sampling(
        "RayleighSommerfeld",
        frequency,
        c0,
        max_transverse_spacing,
        2.0,
    )?;

    let rect_transducer = RectangularTransducer {
        width: transducer.aperture_width(),
        height: transducer.element_length(),
        frequency: Frequency::from_unit::<Hertz>(frequency),
        elements: (transducer.number_elements(), 1),
    };
    let aperture_width = rect_transducer.width.in_unit::<Meter>();
    let n_elem_x = transducer.number_elements();

    let as_x = next_pow2(2 * n_elem_x).max(64);
    let as_y = next_pow2(2).max(64);

    let fnm_config = FNMConfig {
        dx: req.grid.dx,
        dy: req.grid.dy,
        angular_spectrum_size: (as_x, as_y),
        ..FNMConfig::default()
    };

    let mut solver = FastNearfieldSolver::new(fnm_config)
        .map_err(kwavers_core::error::KwaversError::InvalidInput)?;
    solver.set_transducer(rect_transducer);
    solver.set_medium(
        Velocity::from_unit::<MeterPerSecond>(c0),
        MassDensity::from_unit::<KilogramPerCubicMeter>(rho0),
    );

    let velocity = Array2::<Complex64>::from_elem((n_elem_x, 1), Complex64::new(1.0, 0.0));

    let mut planes_by_k: std::collections::HashMap<usize, Array2<Complex64>> =
        std::collections::HashMap::new();
    let x_center = req.grid.origin[0] + 0.5 * (req.grid.nx as f64 - 1.0) * req.grid.dx;
    let y_center = req.grid.origin[1] + 0.5 * (req.grid.ny as f64 - 1.0) * req.grid.dy;
    let elem_width = aperture_width / n_elem_x as f64;
    let mut values = Vec::new();
    for [i, j, k] in sensors {
        use std::collections::hash_map::Entry;
        let pressure_field = match planes_by_k.entry(k) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let z_eval = req.grid.origin[2] + k as f64 * req.grid.dz;
                solver
                    .precompute_factors(z_eval)
                    .map_err(kwavers_core::error::KwaversError::InvalidInput)?;
                let pressure_field = solver
                    .compute_field(&velocity, z_eval)
                    .map_err(kwavers_core::error::KwaversError::InvalidInput)?;
                entry.insert(pressure_field)
            }
        };
        let [pf_nx, pf_ny] = pressure_field.shape();
        let x_phys = req.grid.origin[0] + i as f64 * req.grid.dx;
        let y_phys = req.grid.origin[1] + j as f64 * req.grid.dy;
        let col = (((x_phys - x_center) / elem_width + 0.5 * (pf_nx as f64 - 1.0)).round() as isize)
            .clamp(0, pf_nx.saturating_sub(1) as isize) as usize;
        let row = (((y_phys - y_center) / req.grid.dy + 0.5 * (pf_ny as f64 - 1.0)).round()
            as isize)
            .clamp(0, pf_ny.saturating_sub(1) as isize) as usize;
        values.push(pressure_field[[col, row]].norm());
    }
    Ok(frequency::record(values))
}
