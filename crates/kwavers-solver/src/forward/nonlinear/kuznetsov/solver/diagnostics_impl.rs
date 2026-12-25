//! `ConservationDiagnostics` trait implementation for `KuznetsovWave`.

use super::wave::KuznetsovWave;
use crate::forward::nonlinear::conservation::{
    acoustic_mass_integral, potential_energy_integral, ConservationDiagnostics,
};

impl ConservationDiagnostics for KuznetsovWave {
    fn calculate_total_energy(&self) -> f64 {
        // Potential acoustic energy integral: ∫∫∫ p²/(2ρ₀c₀²) dV.
        // KuznetsovWave is pressure-only and does not track vector particle velocity u,
        // so the kinetic term ρ₀|u|²/2 is unavailable.
        let dv = self.grid.dx * self.grid.dy * self.grid.dz;
        potential_energy_integral(
            &self.pressure_current,
            self.medium_properties.rho0,
            self.medium_properties.c0,
            dv,
        )
    }

    fn tracks_kinetic_energy(&self) -> bool {
        false
    }

    fn calculate_total_momentum(&self) -> (f64, f64, f64) {
        // KuznetsovWave is a pressure-only formulation without a vector particle velocity u.
        // Returning zero avoids reporting the non-physical telescoping gradient sum ρ₀∇p/c₀.
        (0.0, 0.0, 0.0)
    }

    fn calculate_total_mass(&self) -> f64 {
        // For acoustic waves: ρ = ρ₀(1 + p/(ρ₀c₀²))
        let dv = self.grid.dx * self.grid.dy * self.grid.dz;
        acoustic_mass_integral(
            &self.pressure_current,
            self.medium_properties.rho0,
            self.medium_properties.c0,
            dv,
        )
    }
}
