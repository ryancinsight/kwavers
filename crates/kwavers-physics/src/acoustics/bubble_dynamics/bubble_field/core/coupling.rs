use super::model::BubbleField;

impl BubbleField {
    /// Compute the secondary Bjerknes pressure contribution at every bubble
    /// position due to the instantaneous radiation of all other bubbles.
    ///
    /// In an incompressible liquid the velocity potential from bubble i is
    /// φ_i = −R_i²Ṙ_i / r.  The unsteady-Bernoulli pressure perturbation at
    /// distance d is therefore
    ///
    /// ```text
    /// p_secondary_j = Σ_{i≠j}  ρ_L [R_i² R̈_i + 2 R_i Ṙ_i²] / d_ij
    /// ```
    ///
    /// (Brennen 1995, Eq. 3.78; Crum 1975)
    ///
    /// Pairs with `d_ij = 0` and pairs where `R_i / d_ij < coupling_threshold`
    /// are skipped.
    ///
    /// Returns one `(position, pressure)` entry per bubble, in the map's
    /// iteration order.
    #[must_use]
    pub fn secondary_pressures(&self) -> Vec<((usize, usize, usize), f64)> {
        let (dx, dy, dz) = self.grid_spacing;

        // One pass over the map gathers each source's grid coordinates,
        // radius and monopole strength ρ_L (R²R̈ + 2RṘ²) into contiguous
        // storage; the O(N²) pair sum then reads flat memory instead of
        // hashing every source position for every receiver.
        let sources: Vec<([f64; 3], f64, f64)> = self
            .bubbles
            .iter()
            .map(|(&(i, j, k), state)| {
                let r = state.radius;
                let rdot = state.wall_velocity;
                let strength = self.rho_liquid
                    * (r * r).mul_add(state.wall_acceleration, 2.0 * r * rdot * rdot);
                ([i as f64, j as f64, k as f64], r, strength)
            })
            .collect();

        self.bubbles
            .keys()
            .zip(&sources)
            .enumerate()
            .map(|(idx_j, (&pos_j, &(x_j, _, _)))| {
                let mut p_j = 0.0;
                for (idx_i, &(x_i, r_i, strength_i)) in sources.iter().enumerate() {
                    if idx_i == idx_j {
                        continue;
                    }
                    let delta_x = (x_i[0] - x_j[0]) * dx;
                    let delta_y = (x_i[1] - x_j[1]) * dy;
                    let delta_z = (x_i[2] - x_j[2]) * dz;
                    let d_ij = delta_z
                        .mul_add(delta_z, delta_x.mul_add(delta_x, delta_y * delta_y))
                        .sqrt();

                    if d_ij == 0.0 || r_i / d_ij < self.coupling_threshold {
                        continue;
                    }
                    p_j += strength_i / d_ij;
                }
                (pos_j, p_j)
            })
            .collect()
    }
}
