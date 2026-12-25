/// Shell properties for encapsulated bubbles
#[derive(Debug, Clone)]
pub struct ShellProperties {
    /// Shell thickness \[m\]
    pub thickness: f64,
    /// Shell shear modulus \[Pa\]
    pub shear_modulus: f64,
    /// Shell shear viscosity [Pa·s]
    pub shear_viscosity: f64,
    /// Shell density [kg/m³]
    pub density: f64,
    /// Initial surface tension [N/m] (for Marmottant model)
    pub sigma_initial: f64,
    /// Buckling radius \[m\] (Marmottant model)
    pub r_buckling: f64,
    /// Rupture radius \[m\] (Marmottant model)  
    pub r_rupture: f64,
    /// Elastic modulus for shell (Church model) [N/m]
    pub elastic_modulus: f64,
}

impl Default for ShellProperties {
    fn default() -> Self {
        // Typical lipid shell properties (SonoVue/Definity-like)
        // Based on Gorce et al. (2000) and Stride & Coussios (2010)
        use kwavers_core::constants::cavitation::DENSITY_SHELL_LIPID;
        Self {
            thickness: 3.0e-9,            // 3 nm (typical lipid shell)
            shear_modulus: 50.0e6,        // 50 MPa (lipid)
            shear_viscosity: 0.5,         // 0.5 Pa·s (lipid)
            density: DENSITY_SHELL_LIPID, // 1100.0 kg/m³ — Gorce et al. (2000)
            sigma_initial: 0.04,          // 40 mN/m (initial tension)
            r_buckling: 0.0,              // Computed from equilibrium
            r_rupture: 0.0,               // Computed based on shell strain
            elastic_modulus: 0.5,         // 0.5 N/m (Church model)
        }
    }
}

impl ShellProperties {
    /// Create properties for lipid shell (SonoVue/Definity type)
    #[must_use]
    pub fn lipid_shell() -> Self {
        Self::default()
    }

    /// Create properties for protein shell (Albunex type)
    #[must_use]
    pub fn protein_shell() -> Self {
        use kwavers_core::constants::cavitation::DENSITY_SHELL_PROTEIN;
        Self {
            thickness: 15.0e-9,             // 15 nm (thicker protein)
            shear_modulus: 100.0e6,         // 100 MPa (stiffer)
            shear_viscosity: 1.5,           // 1.5 Pa·s (more viscous)
            density: DENSITY_SHELL_PROTEIN, // 1200.0 kg/m³ — Stride & Coussios (2010)
            sigma_initial: 0.056,           // 56 mN/m
            ..Self::default()
        }
    }

    /// Create properties for polymer shell
    #[must_use]
    pub fn polymer_shell() -> Self {
        use kwavers_core::constants::cavitation::DENSITY_SHELL_POLYMER;
        Self {
            thickness: 200.0e-9,            // 200 nm (much thicker)
            shear_modulus: 500.0e6,         // 500 MPa (very stiff)
            shear_viscosity: 5.0,           // 5 Pa·s (highly viscous)
            density: DENSITY_SHELL_POLYMER, // 1050.0 kg/m³ — Stride & Coussios (2010)
            sigma_initial: 0.072,           // 72 mN/m
            elastic_modulus: 5.0,           // 5 N/m (stiffer)
            ..Self::default()
        }
    }

    /// Compute buckling and rupture radii based on equilibrium
    ///
    /// # Arguments
    /// * `r0` - Equilibrium radius \[m\]
    /// * `p0` - Ambient pressure \[Pa\]
    ///
    /// # References
    /// - Marmottant et al. (2005), Equations 12-13
    pub fn compute_critical_radii(&mut self, r0: f64, _p0: f64) {
        if self.elastic_modulus > 0.0 && r0 > 0.0 {
            let sigma_init = self.sigma_initial.max(0.0);
            // Marmottant et al. (2005): R_b chosen so σ(R₀) = χ(R₀²/R_b² - 1) = σ_initial.
            self.r_buckling = r0 / (1.0 + sigma_init / self.elastic_modulus).sqrt();
            // Rupture occurs once surface tension reaches break threshold (≥ water surface tension).
            let sigma_break =
                sigma_init.max(kwavers_core::constants::cavitation::SURFACE_TENSION_WATER);
            self.r_rupture = self.r_buckling * (1.0 + sigma_break / self.elastic_modulus).sqrt();
        } else {
            self.r_buckling = 0.85 * r0;
            self.r_rupture = 1.15 * r0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::ATMOSPHERIC_PRESSURE;

    #[test]
    fn test_shell_properties_defaults() {
        let shell = ShellProperties::default();
        assert!(shell.thickness > 0.0);
        assert!(shell.shear_modulus > 0.0);
        assert!(shell.shear_viscosity > 0.0);
    }

    #[test]
    fn test_shell_types() {
        let lipid = ShellProperties::lipid_shell();
        let protein = ShellProperties::protein_shell();
        let polymer = ShellProperties::polymer_shell();

        // Protein should be stiffer than lipid
        assert!(protein.shear_modulus > lipid.shear_modulus);
        // Polymer should be thickest
        assert!(polymer.thickness > protein.thickness);
        assert!(polymer.thickness > lipid.thickness);
    }

    #[test]
    fn test_critical_radii_computation() {
        let mut shell = ShellProperties::default();
        let r0 = 2e-6; // 2 microns
        let p0 = ATMOSPHERIC_PRESSURE; // 1 atm

        shell.compute_critical_radii(r0, p0);

        // Buckling radius should be less than equilibrium
        assert!(shell.r_buckling < r0);
        assert!(shell.r_buckling > 0.5 * r0); // Reasonable range

        // Rupture radius should be greater than equilibrium
        assert!(shell.r_rupture > r0);
        assert!(shell.r_rupture < 2.0 * r0); // Reasonable range
    }
}
