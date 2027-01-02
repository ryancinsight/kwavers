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

// SI-only compatibility boundary between the workspace and Electra quantities.
use aequitas::systems::si::quantities::{
    Area, Capacitance, Dimensionless, ElectricPotential, Frequency, Length, Power,
};
use aequitas_014::systems::si::{constants::VACUUM_PERMITTIVITY, quantities as si};

pub(crate) fn plate_capacitance(
    area: Area,
    spacing: Length,
    relative: Dimensionless,
) -> Capacitance {
    Capacitance::from_base(
        electra_ac::mems::parallel_plate_capacitance(
            VACUUM_PERMITTIVITY * relative.into_base(),
            si::Area::from_base(area.into_base()),
            si::Length::from_base(spacing.into_base()),
        )
        .into_base(),
    )
}

fn dielectric_loss(
    frequency: Frequency,
    capacitance: Capacitance,
    peak: ElectricPotential,
    tangent: Dimensionless,
) -> Power {
    Power::from_base(
        electra_ac::mems::dielectric_loss_power(
            si::Frequency::from_base(frequency.into_base()),
            si::Capacitance::from_base(capacitance.into_base()),
            si::ElectricPotential::from_base(peak.into_base()),
            si::Dimensionless::from_base(tangent.into_base()),
        )
        .into_base(),
    )
}
