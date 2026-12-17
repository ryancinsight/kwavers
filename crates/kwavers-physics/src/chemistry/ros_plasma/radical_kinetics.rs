//! Radical reaction kinetics in aqueous phase
//!
//! Reactions of ROS in the liquid surrounding the bubble

use super::ros_species::ROSSpecies;
use aequitas::systems::si::quantities::{Length, MolarConcentration, ReciprocalTime, Time};
use kwavers_core::constants::cavitation::L_TO_M3;
use kwavers_core::constants::chemistry::{
    EA_H2O2_OH, G_OH_NEUTRAL_PH, K_H2O2_OH, K_HO2_SELF_DISMUTATION, K_HO2_SUPEROXIDE,
    K_H_ATOM_RECOMBINATION, K_OH_SELF_RECOMBINATION, K_OZONE_OH, K_SINGLET_OXYGEN_DECAY,
};
use kwavers_core::constants::fundamental::{AVOGADRO, GAS_CONSTANT};
use kwavers_core::constants::numerical::EV_PER_JOULE;
use std::collections::HashMap;

mod implicit;
pub use implicit::{
    AqueousIntegrationError, AqueousIntegrationStats, AqueousReactionIntegrator, ROS_SPECIES_COUNT,
};

/// Environmental dependence of a reaction coefficient.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateCondition {
    /// No additional environmental factor.
    Fixed,
    /// Buffered proton activity for superoxide protonation.
    Protonation,
    /// Buffered dissolved molecular oxygen.
    Oxygen,
    /// Dissolved CO2 times the peroxynitrite anion fraction.
    CarbonDioxide,
    /// Buffered active SOD.
    SuperoxideDismutase,
    /// Protonated fraction of the total peroxynitrite pool.
    PeroxynitrousAcid,
    /// Acid times anion fraction of total peroxynitrite.
    PeroxynitritePair,
}

/// Dilute aqueous fixed-reservoir approximation. Reservoir depletion and
/// stable reaction products are not tracked. No tissue scavenging is assumed.
#[derive(Debug, Clone, Copy)]
pub struct AqueousReservoirs {
    /// Ground-state dissolved molecular oxygen.
    pub oxygen: MolarConcentration,
    /// Dissolved CO2, not bicarbonate or total inorganic carbon.
    pub carbon_dioxide: MolarConcentration,
    /// Active SOD enzyme concentration.
    pub active_sod: MolarConcentration,
}

impl Default for AqueousReservoirs {
    fn default() -> Self {
        Self {
            oxygen: MolarConcentration::from_base(0.26),
            carbon_dioxide: MolarConcentration::from_base(0.0),
            active_sod: MolarConcentration::from_base(0.0),
        }
    }
}

/// Radical reaction in aqueous phase
#[derive(Debug, Clone)]
pub struct RadicalReaction {
    /// Reaction name
    pub name: String,
    /// Reactant species
    pub reactants: Vec<(ROSSpecies, f64)>,
    /// Product species
    pub products: Vec<(ROSSpecies, f64)>,
    /// Published molar coefficient at its documented reference temperature;
    /// includes any buffered reactant order before environmental reduction.
    pub rate_constant: f64,
    /// Activation energy (J/mol)
    pub activation_energy: f64,
    /// pH dependence factor
    pub ph_factor: f64,
    /// Additional environmental coefficient factor.
    pub condition: RateCondition,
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
    /// Fixed aqueous reactant reservoirs.
    pub reservoirs: AqueousReservoirs,
}

impl RadicalKinetics {
    /// Create new radical kinetics solver
    #[must_use]
    pub fn new(ph: f64, temperature: f64) -> Self {
        let mut kinetics = Self {
            reactions: Vec::new(),
            ph,
            temperature,
            reservoirs: AqueousReservoirs::default(),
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
            condition: RateCondition::Fixed,
        });

        // Explicit HO2/O2 radical speciation. H+ is a fixed-pH reservoir.
        // Divisek & Kastening (1975), DOI 10.1016/0368-1874(75)85147-1.
        // Dissociation follows detailed balance at pKa 4.8.
        self.reactions.push(RadicalReaction {
            name: "Superoxide protonation".to_owned(),
            reactants: vec![(ROSSpecies::Superoxide, 1.0)],
            products: vec![(ROSSpecies::HydroperoxylRadical, 1.0)],
            rate_constant: 5.0e10,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Protonation,
        });
        self.reactions.push(RadicalReaction {
            name: "Hydroperoxyl dissociation".to_owned(),
            reactants: vec![(ROSSpecies::HydroperoxylRadical, 1.0)],
            products: vec![(ROSSpecies::Superoxide, 1.0)],
            rate_constant: 5.0e10 * 10f64.powf(-4.8),
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Fixed,
        });
        // Bielski et al. (1985): extent coefficients, not disappearance rates.
        // Ground-state oxygen and buffered protons are outside the ROS inventory.
        self.reactions.push(RadicalReaction {
            name: "HO2 self-dismutation".to_owned(),
            reactants: vec![(ROSSpecies::HydroperoxylRadical, 2.0)],
            products: vec![(ROSSpecies::HydrogenPeroxide, 1.0)],
            rate_constant: K_HO2_SELF_DISMUTATION,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Fixed,
        });
        self.reactions.push(RadicalReaction {
            name: "HO2-superoxide dismutation".to_owned(),
            reactants: vec![
                (ROSSpecies::HydroperoxylRadical, 1.0),
                (ROSSpecies::Superoxide, 1.0),
            ],
            products: vec![(ROSSpecies::HydrogenPeroxide, 1.0)],
            rate_constant: K_HO2_SUPEROXIDE,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Fixed,
        });
        self.reactions.push(RadicalReaction {
            name: "SOD catalytic superoxide consumption".to_owned(),
            reactants: vec![(ROSSpecies::Superoxide, 1.0)],
            products: vec![(ROSSpecies::HydrogenPeroxide, 0.5)],
            rate_constant: 2.37e9,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::SuperoxideDismutase,
        });
        // Lewis & Deen (1994): NO loss = 4 k [NO]^2 [O2].
        // Two NO per effective event => extent coefficient 2*k*[O2].
        // Stable nitrogen products are not tracked.
        self.reactions.push(RadicalReaction {
            name: "NO autoxidation".to_owned(),
            reactants: vec![(ROSSpecies::NitricOxide, 2.0)],
            products: vec![],
            rate_constant: 2.0 * 2.1e6,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Oxygen,
        });
        self.reactions.push(RadicalReaction {
            name: "NO-superoxide coupling".to_owned(),
            reactants: vec![
                (ROSSpecies::NitricOxide, 1.0),
                (ROSSpecies::Superoxide, 1.0),
            ],
            products: vec![(ROSSpecies::Peroxynitrite, 1.0)],
            rate_constant: 6.7e9,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Fixed,
        });
        // Molina et al. (2013), pKa 6.7 at I=0.2 M, phosphate, 25 C.
        // ONOO field represents total ONOOH + ONOO-. CO2 coefficient:
        // Denicola et al. (1996), 37 C. No unsupported T interpolation.
        // Stable reaction products are not tracked.
        self.reactions.push(RadicalReaction {
            name: "Peroxynitrous acid isomerization".to_owned(),
            reactants: vec![(ROSSpecies::Peroxynitrite, 1.0)],
            products: vec![],
            rate_constant: 1.11,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::PeroxynitrousAcid,
        });
        self.reactions.push(RadicalReaction {
            name: "Peroxynitrite disproportionation".to_owned(),
            reactants: vec![(ROSSpecies::Peroxynitrite, 2.0)],
            products: vec![],
            rate_constant: 1.3e3,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::PeroxynitritePair,
        });
        self.reactions.push(RadicalReaction {
            name: "Peroxynitrite CO2 reaction".to_owned(),
            reactants: vec![(ROSSpecies::Peroxynitrite, 1.0)],
            products: vec![],
            rate_constant: 5.8e4,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::CarbonDioxide,
        });
        // NIST recommended H + O2 -> HO2; H + H -> H2 (untracked).
        self.reactions.push(RadicalReaction {
            name: "Hydrogen oxygen reaction".to_owned(),
            reactants: vec![(ROSSpecies::AtomicHydrogen, 1.0)],
            products: vec![(ROSSpecies::HydroperoxylRadical, 1.0)],
            rate_constant: 1.2e10,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Oxygen,
        });
        self.reactions.push(RadicalReaction {
            name: "Hydrogen recombination".to_owned(),
            reactants: vec![(ROSSpecies::AtomicHydrogen, 2.0)],
            products: vec![],
            rate_constant: K_H_ATOM_RECOMBINATION,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Fixed,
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
            condition: RateCondition::Fixed,
        });

        // Ozone reactions
        self.reactions.push(RadicalReaction {
            name: "Ozone + OH".to_owned(),
            reactants: vec![(ROSSpecies::Ozone, 1.0), (ROSSpecies::HydroxylRadical, 1.0)],
            products: vec![(ROSSpecies::HydroperoxylRadical, 1.0)],
            rate_constant: K_OZONE_OH,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Fixed,
        });

        // Singlet oxygen quenching
        self.reactions.push(RadicalReaction {
            name: "Singlet oxygen decay".to_owned(),
            reactants: vec![(ROSSpecies::SingletOxygen, 1.0)],
            products: vec![], // Decays to ground state O2
            rate_constant: K_SINGLET_OXYGEN_DECAY,
            activation_energy: 0.0,
            ph_factor: 0.0,
            condition: RateCondition::Fixed,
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

        let acid_fraction = 1.0 / (1.0 + 10f64.powf(self.ph - 6.7));
        let environmental = match reaction.condition {
            RateCondition::Fixed => 1.0,
            RateCondition::Protonation => 10f64.powf(-self.ph),
            RateCondition::Oxygen => self.reservoirs.oxygen.into_base() * L_TO_M3,
            RateCondition::CarbonDioxide => {
                (1.0 - acid_fraction) * self.reservoirs.carbon_dioxide.into_base() * L_TO_M3
            }
            RateCondition::SuperoxideDismutase => self.reservoirs.active_sod.into_base() * L_TO_M3,
            RateCondition::PeroxynitrousAcid => acid_fraction,
            RateCondition::PeroxynitritePair => acid_fraction * (1.0 - acid_fraction),
        };
        k_t * ph_correction * environmental
    }

    /// Effective reaction-extent coefficient in coherent SI units.
    /// Reservoir factors are evaluated before conversion; the remaining
    /// dynamic reactant orders determine the conversion exponent.
    #[must_use]
    pub fn si_rate_constant(&self, reaction: &RadicalReaction) -> f64 {
        let order = reaction
            .reactants
            .iter()
            .map(|(_, order)| order)
            .sum::<f64>();
        self.rate_constant(reaction) * L_TO_M3.powf(order - 1.0)
    }

    /// Calculate species production and consumption rates in mol/(m³·s).
    ///
    /// Input concentrations are in mol/m³. Published molar coefficients are
    /// converted once to SI before evaluating mass action.
    #[must_use]
    pub fn calculate_rates(
        &self,
        concentrations: &HashMap<ROSSpecies, f64>,
    ) -> HashMap<ROSSpecies, f64> {
        let mut rate_changes: HashMap<ROSSpecies, f64> = HashMap::new();

        for reaction in &self.reactions {
            let coefficient = self.si_rate_constant(reaction);
            let rate = mass_action_si(
                reaction,
                coefficient,
                |species| concentrations.get(&species).copied().unwrap_or(0.0),
                None,
            );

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
                condition: RateCondition::Fixed,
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
                    condition: RateCondition::Fixed,
                });
            }
        }
    }
}

/// Shared mass-action product and its analytic derivative. Integer orders
/// avoid powf and preserve signed Newton trial states; the Jacobian never
/// divides by a concentration, including when it is zero.
fn mass_action_si(
    reaction: &RadicalReaction,
    coefficient: f64,
    concentration: impl Fn(ROSSpecies) -> f64,
    differentiate: Option<usize>,
) -> f64 {
    let mut rate = coefficient;
    for (index, &(species, order)) in reaction.reactants.iter().enumerate() {
        let exponent = if differentiate == Some(index) {
            if order == 0.0 {
                return 0.0;
            }
            rate *= order;
            order - 1.0
        } else {
            order
        };
        let c = concentration(species);
        rate *= if exponent == 0.0 {
            1.0
        } else if exponent == 1.0 {
            c
        } else if exponent == 2.0 {
            c * c
        } else if exponent == 3.0 {
            c * c * c
        } else {
            c.powf(exponent)
        };
    }
    rate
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

/// RMS displacement over a specified elapsed time, not a penetration prediction.
#[must_use]
pub fn radical_rms_displacement(species: ROSSpecies, time: Time, dimensions: u8) -> Option<Length> {
    let t = time.into_base();
    if !t.is_finite() || t < 0.0 || !(1..=3).contains(&dimensions) {
        return None;
    }
    Some(Length::from_base(
        (2.0 * f64::from(dimensions) * species.diffusion_coefficient() * t).sqrt(),
    ))
}

/// Steady first-order reaction-diffusion attenuation length for a specified loss.
#[must_use]
pub fn radical_attenuation_length(species: ROSSpecies, loss: ReciprocalTime) -> Option<Length> {
    let lambda = loss.into_base();
    if !lambda.is_finite() || lambda <= 0.0 {
        return None;
    }
    Some(Length::from_base(
        (species.diffusion_coefficient() / lambda).sqrt(),
    ))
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
            condition: RateCondition::Fixed,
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
    fn equilibrium_superoxide_dismutation_matches_reference() {
        for (ph, expected) in [(7.0, 6.044e5), (7.4, 2.424e5)] {
            let kinetics = RadicalKinetics::new(ph, 298.15);
            let f = 1.0 / (1.0 + 10f64.powf(ph - 4.8));
            let c = 1e-3;
            let rates = kinetics.calculate_rates(&HashMap::from([
                (ROSSpecies::Superoxide, c * (1.0 - f)),
                (ROSSpecies::HydroperoxylRadical, c * f),
            ]));
            let observed = rates[&ROSSpecies::HydrogenPeroxide] / (c * c * L_TO_M3);
            assert!((observed / expected - 1.0).abs() < 0.002);
            assert_eq!(rates[&ROSSpecies::SingletOxygen], 0.0);
        }
    }

    #[test]
    fn no_and_hydrogen_depend_on_oxygen_reservoir() {
        let mut kinetics = RadicalKinetics::new(7.0, 298.15);
        let no = HashMap::from([(ROSSpecies::NitricOxide, 1e-3)]);
        let rates = kinetics.calculate_rates(&no);
        assert!((rates[&ROSSpecies::NitricOxide] + 2.184e-6).abs() < 1e-15);
        let h = HashMap::from([(ROSSpecies::AtomicHydrogen, 1e-3)]);
        let rates = kinetics.calculate_rates(&h);
        assert!((rates[&ROSSpecies::HydroperoxylRadical] - 3120.0).abs() < 1e-9);
        kinetics.reservoirs.oxygen = MolarConcentration::from_base(0.0);
        assert_eq!(kinetics.calculate_rates(&no)[&ROSSpecies::NitricOxide], 0.0);
        assert_eq!(
            kinetics.calculate_rates(&h)[&ROSSpecies::HydroperoxylRadical],
            0.0
        );
    }

    #[test]
    fn no_superoxide_produces_peroxynitrite_with_si_extent() {
        let kinetics = RadicalKinetics::new(7.0, 298.15);
        let rates = kinetics.calculate_rates(&HashMap::from([
            (ROSSpecies::NitricOxide, 1e-3),
            (ROSSpecies::Superoxide, 1e-3),
        ]));
        assert!((rates[&ROSSpecies::Peroxynitrite] - 6.7).abs() < 1e-12);
    }

    #[test]
    fn peroxynitrite_sink_changes_with_ph_and_co2() {
        let mut kinetics = RadicalKinetics::new(7.4, 298.15);
        let state = HashMap::from([(ROSSpecies::Peroxynitrite, 1e-3)]);
        let before = kinetics.calculate_rates(&state)[&ROSSpecies::Peroxynitrite];
        kinetics.reservoirs.carbon_dioxide = MolarConcentration::from_base(1.3);
        let after = kinetics.calculate_rates(&state)[&ROSSpecies::Peroxynitrite];
        let expected = 5.8e4 * 1.3e-3 * (1.0 - 1.0 / (1.0 + 10f64.powf(0.7))) * 1e-3;
        assert!((before - after - expected).abs() < 1e-12);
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
        let length =
            radical_rms_displacement(ROSSpecies::NitricOxide, Time::from_base(1e-6), 3).unwrap();
        assert!((length.into_base() - 1.151520733e-7).abs() < 1e-15);
    }
}
