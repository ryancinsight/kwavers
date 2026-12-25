use super::WesterveltWave;
use crate::forward::nonlinear::conservation::{
    acoustic_mass_integral, potential_energy_integral, ConservationDiagnostics,
};

impl ConservationDiagnostics for WesterveltWave {
    fn calculate_total_energy(&self) -> f64 {
        // Potential acoustic energy integral: ∫∫∫ p²/(2ρ₀c₀²) dV.
        // WesterveltWave is pressure-only and does not track vector particle velocity u,
        // so the kinetic term ρ₀|u|²/2 is unavailable.
        if let (Some(ref grid), Some(ref props)) = (&self.grid_cache, &self.medium_properties) {
            let dv = grid.dx * grid.dy * grid.dz;
            let pressure = &self.pressure_buffers[self.buffer_indices[1]];
            potential_energy_integral(pressure, props.rho0, props.c0, dv)
        } else {
            0.0
        }
    }

    fn tracks_kinetic_energy(&self) -> bool {
        false
    }

    fn calculate_total_momentum(&self) -> (f64, f64, f64) {
        // WesterveltWave is a pressure-only formulation without a vector particle velocity u.
        // Returning zero avoids reporting the non-physical telescoping gradient sum ρ₀∇p/c₀.
        (0.0, 0.0, 0.0)
    }

    fn calculate_total_mass(&self) -> f64 {
        // For acoustic waves: ρ = ρ₀(1 + p/(ρ₀c₀²)); Total mass: ∫∫∫ ρ dV
        if let (Some(ref grid), Some(ref props)) = (&self.grid_cache, &self.medium_properties) {
            let dv = grid.dx * grid.dy * grid.dz;
            let pressure = &self.pressure_buffers[self.buffer_indices[1]];
            acoustic_mass_integral(pressure, props.rho0, props.c0, dv)
        } else {
            0.0
        }
    }
}
