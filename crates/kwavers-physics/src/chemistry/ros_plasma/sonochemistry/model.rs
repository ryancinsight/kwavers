//! Core sonochemistry model and yield tracking

use super::super::{
    plasma_reactions::PlasmaChemistry,
    radical_kinetics::{
        AqueousIntegrationError, AqueousReactionIntegrator, RadicalKinetics, ROS_SPECIES_COUNT,
    },
    ros_species::{calculate_ros_generation, ROSConcentrations, ROSSpecies},
};
use super::transfer::estimate_collapse_energy;
use aequitas::systems::si::quantities::{Length, MolarConcentration, Time};
use kwavers_core::constants::fundamental::AVOGADRO;
use leto::Array3;
use std::collections::HashMap;

/// Sonochemical yield parameters
#[derive(Debug, Clone)]
pub struct SonochemicalYield {
    /// OH radical yield per collapse (molecules)
    pub oh_yield: f64,
    /// H2O2 yield per collapse (molecules)
    pub h2o2_yield: f64,
    /// Total ROS yield per collapse (molecules)
    pub total_ros_yield: f64,
    /// Energy efficiency (molecules/J)
    pub energy_efficiency: f64,
}

/// Bubble state for sonochemistry calculations
#[derive(Debug, Clone)]
pub struct SonochemBubbleState {
    pub radius: f64,
    pub temperature: f64,
    pub pressure_internal: f64,
    pub n_gas: f64,
    pub n_vapor: f64,
    pub is_collapsing: bool,
}

/// Integrated sonochemistry model
#[derive(Debug)]
pub struct SonochemistryModel {
    /// ROS concentration fields
    pub ros_concentrations: ROSConcentrations,
    /// Plasma chemistry solver
    pub plasma_chemistry: Option<PlasmaChemistry>,
    /// Radical kinetics solver
    pub radical_kinetics: RadicalKinetics,
    /// Sonochemical yields
    pub yields: HashMap<(usize, usize, usize), SonochemicalYield>,
    /// Grid shape
    shape: (usize, usize, usize),
    /// pH field
    pub(crate) ph_field: Array3<f64>,
}

impl SonochemistryModel {
    /// Create new sonochemistry model
    #[must_use]
    pub fn new(nx: usize, ny: usize, nz: usize, initial_ph: f64) -> Self {
        let shape = (nx, ny, nz);

        Self {
            ros_concentrations: ROSConcentrations::new(nx, ny, nz),
            plasma_chemistry: None,
            radical_kinetics: RadicalKinetics::new(initial_ph, 298.15),
            yields: HashMap::new(),
            shape,
            ph_field: Array3::from_elem([nx, ny, nz], initial_ph),
        }
    }

    /// Update ROS generation from bubble collapse, then advance liquid chemistry.
    ///
    /// # Errors
    /// Returns an integration error for invalid inputs or an unsuccessful aqueous solve.
    pub fn update_ros_generation(
        &mut self,
        bubble_states: &Array3<SonochemBubbleState>,
        dt: Time,
        grid_spacing: [Length; 3],
    ) -> Result<(), AqueousIntegrationError> {
        let dt_s = dt.into_base();
        if !dt_s.is_finite()
            || dt_s < 0.0
            || grid_spacing
                .iter()
                .any(|h| !h.as_base().is_finite() || *h.as_base() <= 0.0)
        {
            return Err(AqueousIntegrationError::InvalidInput);
        }
        let shape = [self.shape.0, self.shape.1, self.shape.2];
        if bubble_states.shape() != shape || !self.valid_liquid_grid() {
            return Err(AqueousIntegrationError::InvalidInput);
        }
        if dt_s == 0.0 {
            return Ok(());
        }
        // Source deposition and aqueous advancement form one transaction.
        // Preserve the previous fields and yield records on a rejected step.
        let original_fields = self.ros_concentrations.fields.clone();
        let original_yields = std::mem::take(&mut self.yields);

        for ([i, j, k], state) in bubble_states.indexed_iter() {
            if state.is_collapsing && state.temperature > 2000.0 {
                let water_vapor_fraction = state.n_vapor / (state.n_gas + state.n_vapor);
                let generation_rates = calculate_ros_generation(
                    state.temperature,
                    state.pressure_internal,
                    water_vapor_fraction,
                );

                if state.temperature > 3000.0 {
                    let mut plasma =
                        PlasmaChemistry::new(state.temperature, state.pressure_internal);

                    let collapse_time = 1e-9; // ~1 ns typical
                    plasma.update(collapse_time);

                    let plasma_ros = plasma.get_ros_concentrations();

                    let bubble_volume = 4.0 / 3.0 * std::f64::consts::PI * state.radius.powi(3);
                    let mut yield_data = SonochemicalYield {
                        oh_yield: 0.0,
                        h2o2_yield: 0.0,
                        total_ros_yield: 0.0,
                        energy_efficiency: 0.0,
                    };

                    for (species, &conc) in &plasma_ros {
                        let molecules = conc * bubble_volume * AVOGADRO;

                        match species {
                            ROSSpecies::HydroxylRadical => yield_data.oh_yield = molecules,
                            ROSSpecies::HydrogenPeroxide => yield_data.h2o2_yield = molecules,
                            _ => {}
                        }

                        yield_data.total_ros_yield += molecules;
                    }

                    let collapse_energy = estimate_collapse_energy(state);
                    if collapse_energy > 0.0 {
                        yield_data.energy_efficiency = yield_data.total_ros_yield / collapse_energy;
                    }

                    self.yields.insert((i, j, k), yield_data);

                    self.transfer_ros_to_liquid(i, j, k, plasma_ros, state.radius);
                } else {
                    for (species, rate) in generation_rates {
                        if let Some(conc) = self.ros_concentrations.get_mut(species) {
                            conc[[i, j, k]] += rate * dt_s;
                        }
                    }
                }
            }
        }

        let result = self.advance_liquid_phase(dt, grid_spacing);
        if result.is_err() {
            self.ros_concentrations.fields = original_fields;
            self.yields = original_yields;
        }
        result
    }

    fn valid_liquid_grid(&self) -> bool {
        let shape = [self.shape.0, self.shape.1, self.shape.2];
        self.ph_field.shape() == shape
            && self.ros_concentrations.total_ros.shape() == shape
            && self.ros_concentrations.shape == self.shape
            && ROSSpecies::ALL.iter().all(|species| {
                self.ros_concentrations
                    .fields
                    .get(species)
                    .is_some_and(|field| field.shape() == shape)
            })
    }

    /// Transfer ROS from bubble to surrounding liquid
    fn transfer_ros_to_liquid(
        &mut self,
        i: usize,
        j: usize,
        k: usize,
        bubble_ros: HashMap<ROSSpecies, f64>,
        bubble_radius: f64,
    ) {
        let shell_thickness = bubble_radius * 0.1;
        let shell_volume = 4.0 / 3.0
            * std::f64::consts::PI
            * ((bubble_radius + shell_thickness).powi(3) - bubble_radius.powi(3));

        for (species, &bubble_conc) in &bubble_ros {
            if let Some(liquid_conc) = self.ros_concentrations.get_mut(*species) {
                let transfer_fraction = match species {
                    ROSSpecies::HydroxylRadical => 0.9,
                    ROSSpecies::HydrogenPeroxide => 1.0,
                    ROSSpecies::AtomicOxygen => 0.1,
                    ROSSpecies::AtomicHydrogen => 0.1,
                    _ => 0.5,
                };

                let bubble_volume = 4.0 / 3.0 * std::f64::consts::PI * bubble_radius.powi(3);
                let transferred_amount = bubble_conc * bubble_volume * transfer_fraction;
                let liquid_concentration = transferred_amount / shell_volume;

                liquid_conc[[i, j, k]] += liquid_concentration;
            }
        }
    }

    /// Advance aqueous reactions and diffusion without generating new ROS.
    /// Reaction fields are committed only if every voxel integrates successfully.
    /// The reaction workspace is reused across all voxels.
    ///
    /// # Errors
    /// Rejects invalid time, spacing, concentrations or failed implicit solves.
    pub fn advance_liquid_phase(
        &mut self,
        dt: Time,
        grid_spacing: [Length; 3],
    ) -> Result<(), AqueousIntegrationError> {
        let dt_s = dt.into_base();
        let [dx, dy, dz] = grid_spacing.map(|h| h.into_base());
        if !dt_s.is_finite()
            || dt_s < 0.0
            || [dx, dy, dz].iter().any(|h| !h.is_finite() || *h <= 0.0)
        {
            return Err(AqueousIntegrationError::InvalidInput);
        }
        if dt_s == 0.0 {
            return Ok(());
        }
        if !self.valid_liquid_grid() {
            return Err(AqueousIntegrationError::InvalidInput);
        }
        let mut integrator = AqueousReactionIntegrator::new()?;
        let mut next = self.ros_concentrations.fields.clone();
        let mut kinetics = self.radical_kinetics.clone();
        for i in 0..self.shape.0 {
            for j in 0..self.shape.1 {
                for k in 0..self.shape.2 {
                    let index = [i, j, k];
                    let mut state = [MolarConcentration::from_base(0.0); ROS_SPECIES_COUNT];
                    for (species, field) in &self.ros_concentrations.fields {
                        state[species.index()] = MolarConcentration::from_base(field[index]);
                    }
                    kinetics.ph = self.ph_field[index];
                    integrator.advance(&kinetics, &mut state, dt)?;
                    for (species, field) in &mut next {
                        field[index] = state[species.index()].into_base();
                    }
                }
            }
        }
        self.ros_concentrations.fields = next;
        self.ros_concentrations.apply_diffusion(dx, dy, dz, dt_s);
        self.ros_concentrations.update_total();
        Ok(())
    }

    /// Calculate total sonochemical yield
    #[must_use]
    pub fn total_yield(&self) -> SonochemicalYield {
        let mut total = SonochemicalYield {
            oh_yield: 0.0,
            h2o2_yield: 0.0,
            total_ros_yield: 0.0,
            energy_efficiency: 0.0,
        };

        for yield_data in self.yields.values() {
            total.oh_yield += yield_data.oh_yield;
            total.h2o2_yield += yield_data.h2o2_yield;
            total.total_ros_yield += yield_data.total_ros_yield;
        }

        if !self.yields.is_empty() {
            total.energy_efficiency = self
                .yields
                .values()
                .map(|y| y.energy_efficiency)
                .sum::<f64>()
                / self.yields.len() as f64;
        }

        total
    }

    /// Get oxidative stress field
    #[must_use]
    pub fn oxidative_stress(&self) -> Array3<f64> {
        let stress_value = self.ros_concentrations.oxidative_stress_index();
        Array3::from_elem([self.shape.0, self.shape.1, self.shape.2], stress_value)
    }

    /// Update pH based on chemical reactions
    ///
    /// # Panics
    ///
    /// Panics only if the pH field loses its fixed dense shape, so indexed
    /// iteration cannot be formed for the chemical state grid.
    pub fn update_ph(&mut self, dt: f64) {
        if let (Some(h2o2), Some(oh)) = (
            self.ros_concentrations.get(ROSSpecies::HydrogenPeroxide),
            self.ros_concentrations.get(ROSSpecies::HydroxylRadical),
        ) {
            for ([i, j, k], ph) in self
                .ph_field
                .indexed_iter_mut()
                .expect("ph_field indexed_iter_mut failed")
            {
                let h2o2_effect = -0.1 * h2o2[[i, j, k]] / 1e-3;
                let oh_effect = 0.5 * oh[[i, j, k]] / 1e-6;
                *ph = (h2o2_effect + oh_effect).mul_add(dt, *ph).clamp(2.0, 12.0);
            }
        }
    }
}

#[cfg(test)]
mod liquid_phase_tests {
    use super::*;

    #[test]
    fn integrated_liquid_phase_applies_singlet_quenching_only_once() {
        let mut model = SonochemistryModel::new(3, 3, 3, 7.0);
        let initial = 1e-3;
        let species = ROSSpecies::SingletOxygen;
        let field = model.ros_concentrations.get_mut(species).unwrap();
        field.fill(initial);
        let dt = 5e-6;
        let spacing = [Length::from_base(1e-3); 3];
        model
            .advance_liquid_phase(Time::from_base(dt), spacing)
            .unwrap();
        let expected = initial * (-2.9e5_f64 * dt).exp();
        for &cell in model.ros_concentrations.get(species).unwrap().iter() {
            assert!((cell - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn coupled_liquid_phase_matches_separable_reaction_diffusion_mode() {
        // NO with an isolated first-order scavenger. Linear loss commutes
        // with diffusion, so the discrete mode gain is independent of
        // reaction/transport splitting order.
        let species = ROSSpecies::NitricOxide;
        let n = 7;
        let h = 1e-6;
        let dt = 1e-3;
        let lambda: f64 = 100.0;
        let theta = std::f64::consts::PI / n as f64;
        let alpha = 2.21e-9 * dt / (h * h);
        let gain = 1.0 / (1.0 + 2.0 * alpha * (1.0 - theta.cos()));
        let attenuation = (-lambda * dt).exp();
        for axis in 0..3 {
            let mut shape = [1; 3];
            shape[axis] = n;
            let mut model = SonochemistryModel::new(shape[0], shape[1], shape[2], 7.0);
            model.radical_kinetics.reactions.clear();
            model.radical_kinetics.add_scavenger(
                "fixture",
                0.0,
                HashMap::from([(species, lambda)]),
            );
            let initial = 1e-3;
            for i in 0..n {
                let mut index = [0; 3];
                index[axis] = i;
                model.ros_concentrations.get_mut(species).unwrap()[index] =
                    initial * (1.0 + 0.5 * (theta * (i as f64 + 0.5)).cos());
            }
            model
                .advance_liquid_phase(Time::from_base(dt), [Length::from_base(h); 3])
                .unwrap();
            let field = model.ros_concentrations.get(species).unwrap();
            for i in 0..n {
                let mut index = [0; 3];
                index[axis] = i;
                let expected =
                    initial * attenuation * (1.0 + 0.5 * gain * (theta * (i as f64 + 0.5)).cos());
                assert!((field[index] - expected).abs() < initial * 2e-6);
            }
            let expected_mass = initial * n as f64 * attenuation;
            assert!((field.iter().copied().sum::<f64>() / expected_mass - 1.0).abs() < 2e-6);
        }
    }

    #[test]
    fn invalid_liquid_field_shape_is_rejected_before_mutation() {
        let mut model = SonochemistryModel::new(3, 3, 3, 7.0);
        let species = ROSSpecies::NitricOxide;
        model
            .ros_concentrations
            .get_mut(species)
            .unwrap()
            .fill(1e-3);
        model
            .ros_concentrations
            .fields
            .insert(ROSSpecies::HydrogenPeroxide, Array3::zeros([1, 1, 1]));
        assert!(model
            .advance_liquid_phase(Time::from_base(1e-3), [Length::from_base(1e-6); 3])
            .is_err());
        assert!(model
            .ros_concentrations
            .get(species)
            .unwrap()
            .iter()
            .all(|v| (*v - 1e-3).abs() < 1e-15));
    }
}
