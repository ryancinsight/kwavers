//! Micromachined ultrasonic transducer (MUT) element models.
//!
//! First-principles, closed-form models for **CMUT** (capacitive) and **PMUT**
//! (piezoelectric) micromachined cells, plus an IVUS figure-of-merit comparison.
//! Both build on the shared clamped-circular-plate physics in [`plate`]. These
//! back the "CMUT vs PMUT" chapter's simulations and the
//! [`flexible`](crate::flexible) transducer design comparisons.

pub mod cmut;
pub mod comparison;
pub mod crosstalk;
pub mod plate;
pub mod pmut;

pub use cmut::CmutCell;
pub use comparison::{evaluate_ivus, IvusVerdict, IvusWeights, MutKind};
pub use crosstalk::{crosstalk_matrix, mutual_radiation_impedance};
pub use pmut::{PiezoFilm, PmutCell};

use aequitas::systems::si::constants::VACUUM_PERMITTIVITY;
use aequitas::systems::si::quantities::{
    Area, Capacitance, Dimensionless, ElectricPotential, Frequency, Length, Power,
};

pub(crate) fn plate_capacitance(
    area: Area,
    spacing: Length,
    relative: Dimensionless,
) -> Capacitance {
    electra_ac::mems::parallel_plate_capacitance(
        VACUUM_PERMITTIVITY * relative.into_base(),
        area,
        spacing,
    )
}

fn dielectric_loss(
    frequency: Frequency,
    capacitance: Capacitance,
    peak: ElectricPotential,
    tangent: Dimensionless,
) -> Power {
    electra_ac::mems::dielectric_loss_power(frequency, capacitance, peak, tangent)
}
