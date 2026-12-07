//! Radical reaction kinetics in aqueous phase
//!
//! Reactions of ROS in the liquid surrounding the bubble

use super::ros_species::ROSSpecies;
use kwavers_core::constants::cavitation::L_TO_M3;
use kwavers_core::constants::chemistry::{
    EA_H2O2_OH, G_OH_NEUTRAL_PH, K_H2O2_OH, K_H_ATOM_RECOMBINATION, K_OH_SELF_RECOMBINATION,
    K_OZONE_OH, K_SINGLET_OXYGEN_DECAY, K_SUPEROXIDE_DISMUTATION,
};
use kwavers_core::constants::fundamental::{AVOGADRO, GAS_CONSTANT};
use kwavers_core::constants::numerical::EV_PER_JOULE;
use std::collections::HashMap;

/// Radical reaction in aqueous phase
#[derive(Debug, Clone)]
pub struct RadicalReaction {
    /// Reaction name
    pub name: String,
    /// Reactant species
    pub reactants: Vec<(ROSSpecies, f64)>,
    /// Product species
    pub products: Vec<(ROSSpecies, f64)>,
    /// Rate constant at 25°C (M⁻ⁿ⁺¹·s⁻¹ where n is reaction order)
    pub rate_constant: f64,
    /// Activation energy (J/mol)
    pub activation_energy: f64,
    /// pH dependence factor
    pub ph_factor: f64,
}

/// Radical kinetics solver
#[derive(Debug, Clone)]
pub struct RadicalKinetics {
    /// List of radical reactions
    pub reactions: Vec<RadicalReaction>,
    /// Current pH
    pub ph: f64,
    /// Temperature (K)
    pub temperature: f64,
}

impl RadicalKinetics {
    /// Create new radical kinetics solver
    #[must_use]
    pub fn new(ph: f64, temperature: f64) -> Self {
        let mut kinetics = Self {
            reactions: Vec::new(),
            ph,
            temperature,
        };

        kinetics.add_standard_reactions();
        kinetics
    }

    /// Add standard radical reactions in water
    fn add_standard_reactions(&mut self) {
        // Hydroxyl radical reactions
        self.reactions.push(RadicalReaction {
            name: "OH self-recombination".to_owned(),
            reactants: vec![(ROSSpecies::HydroxylRadical, 2.0)],
            products: vec![(ROSSpecies::HydrogenPeroxide, 1.0)],
            rate_constant: K_OH_SELF_RECOMBINATION,
            activation_energy: 0.0,
            ph_factor: 0.0,
        });

        // Superoxide reactions
        self.reactions.push(RadicalReaction {
            name: "Superoxide dismutation".to_owned(),
            reactants: vec![(ROSSpecies::Superoxide, 2.0)],
            products: vec![
                (ROSSpecies::HydrogenPeroxide, 1.0),
                (ROSSpecies::SingletOxygen, 1.0),
            ],
            rate_constant: K_SUPEROXIDE_DISMUTATION,
            activation_energy: 0.0,
            ph_factor: -1.0, // Faster at low pH
        });

        // Fenton-like reactions
        self.reactions.push(RadicalReaction {
            name: "H2O2 + OH".to_owned(),
            reactants: vec![
                (ROSSpecies::HydrogenPeroxide, 1.0),
                (ROSSpecies::HydroxylRadical, 1.0),
            ],
            products: vec![(ROSSpecies::HydroperoxylRadical, 1.0)],
            rate_constant: K_H2O2_OH,
            activation_energy: EA_H2O2_OH,
            ph_factor: 0.0,
        });

        // Ozone reactions
        self.reactions.push(RadicalReaction {
            name: "Ozone + OH".to_owned(),
            reactants: vec![(ROSSpecies::Ozone, 1.0), (ROSSpecies::HydroxylRadical, 1.0)],
            products: vec![(ROSSpecies::HydroperoxylRadical, 1.0)],
            rate_constant: K_OZONE_OH,
            activation_energy: 0.0,
            ph_factor: 0.0,
        });

        // Singlet oxygen quenching
        self.reactions.push(RadicalReaction {
            name: "Singlet oxygen decay".to_owned(),
            reactants: vec![(ROSSpecies::SingletOxygen, 1.0)],
            products: vec![], // Decays to ground state O2
            rate_constant: K_SINGLET_OXYGEN_DECAY,
            activation_energy: 0.0,
            ph_factor: 0.0,
        });
    }

    /// Calculate rate constant at current conditions
    #[must_use]
    pub fn rate_constant(&self, reaction: &RadicalReaction) -> f64 {
        // Arrhenius temperature dependence
        let k_t = reaction.rate_constant
            * (-reaction.activation_energy * (1.0 / self.temperature - 1.0 / 298.15)
                / GAS_CONSTANT)
                .exp();

        // pH dependence
        let ph_correction = if reaction.ph_factor != 0.0 {
            10f64.powf(reaction.ph_factor * (self.ph - 7.0))
        } else {
            1.0
        };

        k_t * ph_correction
    }

    /// Calculate species production and consumption rates in mol/(m³·s).
    ///
    /// Input concentrations are in mol/m³. Reaction constants retain their
    /// molar convention (mol/L), so mass action is evaluated in mol/(L·s)
    /// and the reaction extent rate is converted back to mol/(m³·s).
    #[must_use]
    pub fn calculate_rates(
        &self,
        concentrations: &HashMap<ROSSpecies, f64>,
    ) -> HashMap<ROSSpecies, f64> {
        let mut rate_changes: HashMap<ROSSpecies, f64> = HashMap::new();

        for reaction in &self.reactions {
            let k = self.rate_constant(reaction);

            // Evaluate mass action using molar concentrations.
            let mut rate = k;
            for (species, stoich) in &reaction.reactants {
                if let Some(&conc) = concentrations.get(species) {
                    rate *= (conc * L_TO_M3).powf(*stoich);
                } else {
                    rate = 0.0;
                    break;
                }
            }

            // Convert the reaction extent rate to mol/(m³·s).
            rate /= L_TO_M3;

            // Apply stoichiometry
            for (species, stoich) in &reaction.reactants {
                *rate_changes.entry(*species).or_insert(0.0) -= rate * stoich;
            }

            for (species, stoich) in &reaction.products {
                *rate_changes.entry(*species).or_insert(0.0) += rate * stoich;
            }
        }

        rate_changes
    }

    /// Add pseudo-first-order scavenger reactions (e.g., for dosimetry).
    /// The effective rate constants include scavenger concentration and are in s⁻¹.
    pub fn add_scavenger(
        &mut self,
        scavenger_name: &str,
        oh_rate: f64,
        other_rates: HashMap<ROSSpecies, f64>,
    ) {
        // OH scavenging
        if oh_rate > 0.0 {
            self.reactions.push(RadicalReaction {
                name: format!("{scavenger_name} + OH"),
                reactants: vec![(ROSSpecies::HydroxylRadical, 1.0)],
                products: vec![], // Products not tracked
                rate_constant: oh_rate,
                activation_energy: 0.0,
                ph_factor: 0.0,
            });
        }

        // Other ROS scavenging
        for (species, rate) in other_rates {
            if rate > 0.0 {
                self.reactions.push(RadicalReaction {
                    name: format!("{scavenger_name} + {species:?}"),
                    reactants: vec![(species, 1.0)],
                    products: vec![],
                    rate_constant: rate,
                    activation_energy: 0.0,
                    ph_factor: 0.0,
                });
            }
        }
    }
}

/// Calculate hydroxyl radical yield (G-value) from energy deposition
#[must_use]
pub fn calculate_oh_yield(energy_density: f64, ph: f64) -> f64 {
    // pH correction
    let ph_factor = if ph < 3.0 {
        0.5 // Reduced at very low pH
    } else if ph > 11.0 {
        1.5 // Increased at high pH
    } else {
        1.0
    };

    // Convert energy density [J/m³] to OH concentration [mol/m³]:
    //   G_OH_NEUTRAL_PH [molecules/(100 eV)] × EV_PER_JOULE [eV/J]
    //   × energy_density [J/m³] / (100 × AVOGADRO [molecules/mol])
    G_OH_NEUTRAL_PH * ph_factor * energy_density * EV_PER_JOULE / (100.0 * AVOGADRO)
}

/// Estimate radical diffusion length before recombination
#[must_use]
pub fn radical_diffusion_length(species: ROSSpecies, concentration: f64) -> f64 {
    let d = species.diffusion_coefficient();
    let lifetime = species.lifetime_water();

    // For second-order recombination
    let k_recomb = match species {
        ROSSpecies::HydroxylRadical => K_OH_SELF_RECOMBINATION,
        ROSSpecies::AtomicHydrogen => K_H_ATOM_RECOMBINATION,
        _ => K_SUPEROXIDE_DISMUTATION, // Generic default for unspecified ROS
    };

    // Effective lifetime considering recombination.  Aqueous-phase rate
    // constants k_recomb are in M^-1 s^-1, so the second-order recombination
    // requires concentration in M (mol/L), not mol/m^3.  L_TO_M3 = 1e-3, so
    // 1/L_TO_M3 = 1000 L/m^3 converts mol/m^3 -> mol/L.
    let conc_m = concentration * L_TO_M3; // (mol/m^3) * (m^3 / 1000 L) = mol/L
    let tau_eff = 1.0 / (1.0 / lifetime + k_recomb * conc_m);

    // Diffusion length
    (2.0 * d * tau_eff).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radical_kinetics() {
        let kinetics = RadicalKinetics::new(7.0, 298.15);

        // Test rate constant calculation
        let oh_recomb = &kinetics.reactions[0];
        let k = kinetics.rate_constant(oh_recomb);
        assert!((k - 5.5e9).abs() < 1e7); // Should be close to literature value
    }

    #[test]
    fn hydroxyl_self_recombination_uses_si_concentrations() {
        let kinetics = RadicalKinetics::new(7.0, 298.15);
        let concentrations = HashMap::from([(ROSSpecies::HydroxylRadical, 1.0e-3)]);
        let rates = kinetics.calculate_rates(&concentrations);

        // 1 µM = 1e-3 mol/m³; k = 5.5e9 L/(mol·s).
        // Reaction extent = 5.5 mol/(m³·s), with two OH consumed per event.
        assert!((rates[&ROSSpecies::HydroxylRadical] + 11.0).abs() < 1e-10);
        assert!((rates[&ROSSpecies::HydrogenPeroxide] - 5.5).abs() < 1e-10);
    }

    #[test]
    fn mixed_reactants_and_first_order_scavenging_preserve_units() {
        let mut kinetics = RadicalKinetics::new(7.0, 298.15);
        kinetics.reactions = vec![RadicalReaction {
            name: "Mixed second-order fixture".to_owned(),
            reactants: vec![
                (ROSSpecies::HydroxylRadical, 1.0),
                (ROSSpecies::HydrogenPeroxide, 1.0),
            ],
            products: vec![(ROSSpecies::HydroperoxylRadical, 1.0)],
            rate_constant: 2.0e6,
            activation_energy: 0.0,
            ph_factor: 0.0,
        }];
        kinetics.add_scavenger("fixture", 4.0, HashMap::new());
        let concentrations = HashMap::from([
            (ROSSpecies::HydroxylRadical, 2.0e-3),
            (ROSSpecies::HydrogenPeroxide, 3.0e-3),
        ]);
        let rates = kinetics.calculate_rates(&concentrations);

        // Second-order extent: 0.012 mol/(m³·s); first-order OH loss: 0.008.
        assert!((rates[&ROSSpecies::HydroxylRadical] + 0.020).abs() < 1e-12);
        assert!((rates[&ROSSpecies::HydrogenPeroxide] + 0.012).abs() < 1e-12);
        assert!((rates[&ROSSpecies::HydroperoxylRadical] - 0.012).abs() < 1e-12);

        let missing_reactant = HashMap::from([(ROSSpecies::HydroxylRadical, 2.0e-3)]);
        let rates = kinetics.calculate_rates(&missing_reactant);
        assert!((rates[&ROSSpecies::HydroxylRadical] + 0.008).abs() < 1e-12);
        assert_eq!(rates[&ROSSpecies::HydroperoxylRadical], 0.0);
    }

    #[test]
    fn test_ph_dependence() {
        let kinetics_acid = RadicalKinetics::new(3.0, 298.15);
        let kinetics_base = RadicalKinetics::new(11.0, 298.15);

        // Find superoxide dismutation reaction
        let reaction = kinetics_acid
            .reactions
            .iter()
            .find(|r| r.name.contains("dismutation"))
            .unwrap();

        let k_acid = kinetics_acid.rate_constant(reaction);
        let k_base = kinetics_base.rate_constant(reaction);

        assert!(k_acid > k_base); // Should be faster at low pH
    }

    #[test]
    fn test_oh_yield() {
        let energy = 1e6; // J/m³
        let yield_neutral = calculate_oh_yield(energy, 7.0);
        let yield_acid = calculate_oh_yield(energy, 2.0);

        assert!(yield_neutral > 0.0);
        assert!(yield_acid < yield_neutral); // Lower at acidic pH
    }

    #[test]
    fn test_diffusion_length() {
        let length = radical_diffusion_length(ROSSpecies::HydroxylRadical, 1e-3);
        assert!(length > 0.0 && length < 1e-6); // Should be sub-micron
    }
}
