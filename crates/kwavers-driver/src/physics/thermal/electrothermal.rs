//! Electro-thermal solve family, delegating to [`electra_board_field::thermal`].

use aequitas_014::systems::si::quantities::{
    ElectricCurrent, Length, Power, ThermalConductivity, VolumetricPowerDensity,
};
use electra_ac::conductor::Resistivity;
use electra_board_field::thermal::HeatTransferCoefficient;

use crate::geom::GridSpec;
use crate::physics::ampacity::ipc2221::COPPER_RESISTIVITY_OHM_M;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

use super::ThermalField;

/// Solve `-∇²T + βT = f` on the grid with Dirichlet `T = 0` on the boundary, by Gauss–Seidel.
#[must_use]
pub fn solve_poisson(
    spec: GridSpec,
    f: &[f64],
    k_eff: f64,
    thickness: f64,
    h_conv: f64,
    iters: usize,
) -> ThermalField {
    let q: Vec<_> = f
        .iter()
        .map(|&fi| VolumetricPowerDensity::from_base(fi * k_eff))
        .collect();
    ThermalField::from_electra(electra_board_field::thermal::solve_poisson(
        spec,
        &q,
        ThermalConductivity::from_base(k_eff),
        Length::from_base(thickness),
        HeatTransferCoefficient::from_base(h_conv),
        iters,
    ))
}

/// Build the source field `f = q/k_eff` from placed components.
#[must_use]
pub fn power_source(
    spec: GridSpec,
    comps: &[Component],
    lib: &[FootprintDef],
    watts: impl Fn(&FootprintDef) -> f64,
    k_eff: f64,
    thickness: f64,
) -> Vec<f64> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board_field::thermal::power_source(
        spec,
        &e_comps,
        &e_lib,
        |ef| Power::from_base(watts(&FootprintDef::from_electra(ef.clone()))),
        Length::from_base(thickness),
    )
    .into_iter()
    .map(|q| q.into_base() / k_eff)
    .collect()
}

/// Convenience: solve the board's thermal field from placed components.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn solve_board(
    spec: GridSpec,
    comps: &[Component],
    lib: &[FootprintDef],
    watts: impl Fn(&FootprintDef) -> f64,
    k_eff: f64,
    thickness: f64,
    h_conv: f64,
    iters: usize,
) -> ThermalField {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    ThermalField::from_electra(electra_board_field::thermal::solve_board(
        spec,
        &e_comps,
        &e_lib,
        |ef| Power::from_base(watts(&FootprintDef::from_electra(ef.clone()))),
        ThermalConductivity::from_base(k_eff),
        Length::from_base(thickness),
        HeatTransferCoefficient::from_base(h_conv),
        iters,
    ))
}

/// Electro-thermal solve: device dissipation plus track Joule heating in one temperature field.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn solve_electrothermal(
    spec: GridSpec,
    comps: &[Component],
    lib: &[FootprintDef],
    board: &crate::board::Board,
    watts: impl Fn(&FootprintDef) -> f64,
    current_a: impl Fn(crate::board::NetId) -> f64,
    copper_oz: f64,
    k_eff: f64,
    thickness: f64,
    h_conv: f64,
    iters: usize,
) -> ThermalField {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    ThermalField::from_electra(electra_board_field::thermal::solve_electrothermal(
        spec,
        &e_comps,
        &e_lib,
        board,
        |ef| Power::from_base(watts(&FootprintDef::from_electra(ef.clone()))),
        |n| ElectricCurrent::from_base(current_a(n)),
        electra_board_field::ampacity::CopperWeight::from_oz_per_ft2(copper_oz),
        Resistivity::from_base(COPPER_RESISTIVITY_OHM_M),
        ThermalConductivity::from_base(k_eff),
        Length::from_base(thickness),
        HeatTransferCoefficient::from_base(h_conv),
        iters,
    ))
}
