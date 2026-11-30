use super::state::{density_fraction, GasHeat, HeatGeometry, HeatPressure};
use crate::forward::bubble_dynamics::gas_transfer::DiffusiveBubbleError;
use eunomia::RealField;

impl<T: RealField> GasHeat<T> {
    /// Advance the gas heat equation in y=r/R with fixed surface temperature.
    ///
    /// The ideal gas identity is `(p/p₀) 3∫ y²/(1+q) dy = (n/n₀)(R₀/R)^3`,
    /// where q=T/T₀−1. Continuity and the gas energy balance give the relative
    /// advection speed `u/R−yU/R = −y ṗ/(3γp) + α₀ q_y/((p/p₀)R²)−yU/R`.
    /// See Prosperetti, Crum & Commander (1988), doi:10.1121/1.396198.
    ///
    /// At frozen midpoint coefficients the heat update is linear in the pressure
    /// increment. Factor the tridiagonal system once for both right-hand sides,
    /// then enforce the nonlinear endpoint inventory using a scalar Newton solve.
    /// The caller repeats this solve with updated midpoint coefficients.
    pub(in crate::forward::bubble_dynamics::gas_transfer) fn trial(
        &mut self,
        geometry: HeatGeometry<T>,
        tolerance: T,
    ) -> Result<HeatPressure<T>, DiffusiveBubbleError> {
        let half = T::from_f64(0.5);
        let two = T::from_count(2);
        let mid_pressure = T::ONE + half * (self.old_pressure + self.trial_pressure);
        let rate = (self.trial_pressure - self.old_pressure) / geometry.dt;
        let diffusion = self.diffusivity / (mid_pressure * geometry.radius * geometry.radius);
        let thermal_source = (self.gamma - T::ONE) / (self.gamma * mid_pressure);
        let inverse = self.inverse_step;
        let advection = geometry.velocity / geometry.radius
            + rate / (T::from_count(3) * self.gamma * mid_pressure);
        // The surface is held at the reference temperature. Advance the
        // midpoint stencil and the forward elimination in the same order.
        let mut midpoints = self
            .accepted
            .iter()
            .zip(&self.trial)
            .map(|(&old, &trial)| half * (old + trial))
            .chain(std::iter::once(T::ZERO));
        let mut midpoint = midpoints
            .next()
            .expect("invariant: the surface supplies a midpoint");
        let mut previous = None;
        for ((row, &accepted), next) in self.rows.iter_mut().zip(&self.accepted).zip(midpoints) {
            let temperature = T::ONE + midpoint;
            let center = temperature * diffusion * inverse * inverse;
            let (left, right, upper, base, response) =
                if let Some((previous_midpoint, upper, base, response)) = previous {
                    let y = row.coordinate;
                    let gradient = (next - previous_midpoint) * half * inverse;
                    let drift = (two * temperature * diffusion / y + y * advection
                        - diffusion * gradient)
                        * half
                        * inverse;
                    let left = (center - drift) * half * geometry.dt;
                    let right = (center + drift) * half * geometry.dt;
                    (left, right, left * upper, left * base, left * response)
                } else {
                    // The even spherical temperature has ∇²q(0)=3q_yy(0).
                    (
                        T::ZERO * half * geometry.dt,
                        (T::from_count(6) * center) * half * geometry.dt,
                        T::ZERO,
                        T::ZERO,
                        T::ZERO,
                    )
                };
            let pivot = T::ONE + left + right + upper;
            if !pivot.is_finite() || pivot <= T::ZERO {
                return Err(DiffusiveBubbleError::InvalidState("gas heat pivot"));
            }
            row.upper = -right / pivot;
            row.base = (accepted + base) / pivot;
            row.response = (half * thermal_source * temperature + response) / pivot;
            previous = Some((midpoint, row.upper, row.base, row.response));
            midpoint = next;
        }

        let mut next = None;
        for (row, &accepted) in self.rows.iter_mut().zip(&self.accepted).rev() {
            if let Some((base, response)) = next {
                row.base = row.base - row.upper * base;
                row.response = row.response - row.upper * response;
            }
            next = Some((row.base, row.response));
            row.base = two * row.base - accepted;
            row.response = two * row.response;
        }

        let iso = density_fraction(
            self.radius,
            geometry.endpoint_radius,
            geometry.endpoint_gas_fraction,
        );
        let increment = self.increment(iso, tolerance)?;
        let endpoint = self.old_pressure + increment;
        let mut change = (endpoint - self.trial_pressure).abs();
        for (row, trial) in self.rows.iter().zip(&mut self.trial) {
            let value = row.base + increment * row.response;
            change = change.max((value - *trial).abs());
            *trial = value;
        }
        self.trial_pressure = endpoint;
        Ok(HeatPressure {
            old: self.old_pressure,
            endpoint,
            settled: change <= tolerance,
        })
    }

    fn increment(&self, iso: T, tolerance: T) -> Result<T, DiffusiveBubbleError> {
        let mut increment = self.trial_pressure - self.old_pressure;
        for _ in 0..16 {
            let pressure = T::ONE + self.old_pressure + increment;
            if !pressure.is_finite() || pressure <= T::ZERO {
                return Err(DiffusiveBubbleError::InvalidState("gas heat pressure"));
            }
            let mut integral = T::ZERO;
            let mut derivative = T::ZERO;
            for row in &self.rows {
                let q = row.base + increment * row.response;
                let temperature = T::ONE + q;
                if !temperature.is_finite() || temperature <= T::ZERO {
                    return Err(DiffusiveBubbleError::InvalidState("gas temperature"));
                }
                let weight = row.weight / temperature;
                integral -= weight * q;
                derivative -= weight * row.response / temperature;
            }
            // Use I−1 and the pressure perturbation to preserve sub-ppm changes.
            let residual = self.old_pressure + increment - iso + pressure * integral;
            if residual.abs() <= tolerance {
                return Ok(increment);
            }
            let slope = T::ONE + integral + pressure * derivative;
            if !slope.is_finite() || slope <= T::ZERO {
                return Err(DiffusiveBubbleError::InvalidState(
                    "gas heat pressure derivative",
                ));
            }
            increment -= residual / slope;
        }
        Err(DiffusiveBubbleError::NoConvergence)
    }
}
