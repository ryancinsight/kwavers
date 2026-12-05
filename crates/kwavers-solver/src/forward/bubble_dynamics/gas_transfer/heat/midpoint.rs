use super::state::{GasHeat, HeatGeometry, HeatPressure, density_fraction};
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
        let mut midpoints = self
            .accepted
            .iter()
            .zip(&self.trial)
            .map(|(&accepted, &trial)| half * (accepted + trial));
        let mut current = midpoints.next().unwrap_or(T::ZERO);
        let mut preceding = T::ZERO;
        let mut previous = None;
        for (j, (((&accepted, upper), base), response)) in self
            .accepted
            .iter()
            .zip(&mut self.upper)
            .zip(&mut self.base)
            .zip(&mut self.response)
            .enumerate()
        {
            let next = midpoints.next().unwrap_or(T::ZERO);
            let temperature = T::ONE + current;
            let center = temperature * diffusion * inverse * inverse;
            let (left, right) = if j == 0 {
                // The even spherical temperature has ∇²q(0)=3q_yy(0).
                (T::ZERO, T::from_count(6) * center)
            } else {
                let y = T::from_count(j) / inverse;
                let gradient = (next - preceding) * half * inverse;
                let drift = (two * temperature * diffusion / y + y * advection
                    - diffusion * gradient)
                    * half
                    * inverse;
                (center - drift, center + drift)
            };
            let left = left * half * geometry.dt;
            let right = right * half * geometry.dt;
            let (upper_term, base_term, response_term) = previous
                .map_or((T::ZERO, T::ZERO, T::ZERO), |(u, b, r)| {
                    (left * u, left * b, left * r)
                });
            let pivot = T::ONE + left + right + upper_term;
            if !pivot.is_finite() || pivot <= T::ZERO {
                return Err(DiffusiveBubbleError::InvalidState("gas heat pivot"));
            }
            *upper = -right / pivot;
            *base = (accepted + base_term) / pivot;
            *response = (half * thermal_source * temperature + response_term) / pivot;
            previous = Some((*upper, *base, *response));
            preceding = current;
            current = next;
        }
        // Each row depends only on the already-solved row to its right.
        let mut rows = self
            .upper
            .iter()
            .zip(&mut self.base)
            .zip(&mut self.response)
            .rev();
        if let Some(((_, &mut mut_base), &mut mut_response)) = rows.next() {
            let (mut next_base, mut next_response) = (mut_base, mut_response);
            for ((&upper, base), response) in rows {
                *base = *base - upper * next_base;
                *response = *response - upper * next_response;
                next_base = *base;
                next_response = *response;
            }
        }
        for ((base, &accepted), response) in self
            .base
            .iter_mut()
            .zip(&self.accepted)
            .zip(&mut self.response)
        {
            *base = two * *base - accepted;
            *response = two * *response;
        }

        let iso = density_fraction(
            self.radius,
            geometry.endpoint_radius,
            geometry.endpoint_gas_fraction,
        );
        let increment = self.increment(iso, tolerance)?;
        let endpoint = self.old_pressure + increment;
        let mut change = (endpoint - self.trial_pressure).abs();
        for ((&base, &response), trial) in self.base.iter().zip(&self.response).zip(&mut self.trial)
        {
            let value = base + increment * response;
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
            for ((&base, &response), &weight) in
                self.base.iter().zip(&self.response).zip(&self.weights)
            {
                let q = base + increment * response;
                let temperature = T::ONE + q;
                if !temperature.is_finite() || temperature <= T::ZERO {
                    return Err(DiffusiveBubbleError::InvalidState("gas temperature"));
                }
                let weight = weight / temperature;
                integral -= weight * q;
                derivative -= weight * response / temperature;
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
