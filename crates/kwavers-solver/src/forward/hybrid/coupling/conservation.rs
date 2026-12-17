//! Conservation enforcement for interface coupling

use super::InterfaceGeometry;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use leto::Array3;

/// Conservation enforcer for interface coupling
#[derive(Debug)]
pub struct HybridCouplingConservationEnforcer {
    /// Relative round-off per sample: a trace of `N` samples whose centred
    /// energy is at most `(N·roundoff)²·Σu²` carries no variation that
    /// floating-point subtraction of its mean can resolve.
    roundoff: f64,
}

impl HybridCouplingConservationEnforcer {
    /// Create a new conservation enforcer
    #[must_use]
    pub fn new(_geometry: &InterfaceGeometry) -> Self {
        Self {
            roundoff: f64::EPSILON,
        }
    }

    /// Enforce conservation laws on transferred fields.
    ///
    /// `interpolated` is the source trace resampled onto the target
    /// interface points; `source` is the source interface trace it was
    /// resampled from (same uniform interface spacing, so equal sample sums
    /// mean equal surface integrals). The result carries the **source's**
    /// integral and quadratic energy into the target (#1420); the target's
    /// previous state never enters, so a wave can enter a quiescent region.
    /// # Errors
    /// - Returns [`KwaversError::Validation`] if the two traces differ in shape.
    ///
    pub fn enforce(
        &self,
        interpolated: &Array3<f64>,
        source: &Array3<f64>,
    ) -> KwaversResult<Array3<f64>> {
        if interpolated.shape() != source.shape() {
            return Err(KwaversError::Validation(
                ValidationError::DimensionMismatch {
                    expected: format!("{:?}", source.shape()),
                    actual: format!("{:?}", interpolated.shape()),
                },
            ));
        }

        let mut conserved = interpolated.clone();

        self.enforce_integral_and_energy(&mut conserved, interpolated, source);

        Ok(conserved)
    }

    /// Enforce the source interface integral and quadratic energy.
    ///
    /// ## Theorem
    ///
    /// Let `u` be the interpolated pressure trace and `s` the source pressure
    /// trace over `N` interface points. Set `m_s = sum(s)/N`,
    /// `z = u - mean(u)`, and `v = m_s + alpha z`. Then
    /// `sum(v)=sum(s)` for every `alpha` because `sum(z)=0`. If
    /// `||z||_2 > 0`, choosing
    /// `alpha = sqrt((||s||_2^2 - N m_s^2) / ||z||_2^2)` also gives
    /// `||v||_2 = ||s||_2`. The numerator is non-negative by Cauchy's
    /// inequality. If `z` is zero, the least-distorting conservative field is
    /// the constant source mean. An exact interpolation (`u = s`) gives
    /// `alpha = 1` and `v = u`, so a conservative transfer is left unchanged
    /// (Farhat, Lesoinne & Le Tallec 1998, CMAME 157:95–114: interface
    /// transfers conserve the quantity leaving the source subdomain).
    ///
    /// The numerator is evaluated as `||s - m_s||_2^2`, equal to
    /// `||s||_2^2 - N m_s^2` but free of its cancellation on a large mean,
    /// and `z` counts as zero only below the round-off of subtracting the
    /// mean, `||z||_2^2 <= (N eps)^2 ||u||_2^2` (Higham 2002, *Accuracy and
    /// Stability of Numerical Algorithms*, 2nd ed., Sec. 4.2: summation
    /// error `<= (N-1) eps sum|x_i|`). Both are homogeneous of degree two, so
    /// `enforce(λu, λs) = λ·enforce(u, s)`: the transfer is unit-scale
    /// invariant.
    fn enforce_integral_and_energy(
        &self,
        fields: &mut Array3<f64>,
        interpolated: &Array3<f64>,
        source: &Array3<f64>,
    ) {
        let n = (source.len()) as f64;
        let interpolated_mean = interpolated.iter().sum::<f64>() / n;
        let source_mean = source.iter().sum::<f64>() / n;
        let centered = |values: &Array3<f64>, mean: f64| -> f64 {
            values.iter().map(|&x| (x - mean) * (x - mean)).sum()
        };
        let centered_energy = centered(interpolated, interpolated_mean);
        let interpolated_energy: f64 = interpolated.iter().map(|x| x * x).sum();
        let floor = n * self.roundoff;

        if centered_energy <= floor * floor * interpolated_energy {
            fields.fill(source_mean);
            return;
        }

        let variable_energy = centered(source, source_mean);
        let scale = (variable_energy / centered_energy).sqrt();

        for (field_value, value) in fields.iter_mut().zip(interpolated.iter()) {
            *field_value = source_mean + scale * (value - interpolated_mean);
        }
    }

    /// Get conservation metrics
    #[must_use]
    pub fn get_metrics(&self) -> HybridConservationMetrics {
        HybridConservationMetrics {
            mass_error: 0.0,
            momentum_error: (0.0, 0.0, 0.0),
            energy_error: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry() -> InterfaceGeometry {
        InterfaceGeometry {
            normal_direction: 0,
            plane_position: 0.0,
            extent: (1.0, 1.0),
            area: 1.0,
            num_points: 4,
        }
    }

    fn sum(field: &Array3<f64>) -> f64 {
        field.iter().sum()
    }

    fn energy(field: &Array3<f64>) -> f64 {
        field.iter().map(|x| x * x).sum()
    }

    #[test]
    fn enforcement_matches_source_integral_and_energy() {
        let enforcer = HybridCouplingConservationEnforcer::new(&geometry());
        let interpolated = Array3::from_shape_vec([2, 2, 1], vec![1.0, 2.0, 4.0, 8.0]).unwrap();
        let source = Array3::from_shape_vec([2, 2, 1], vec![3.0, 5.0, 6.0, 10.0]).unwrap();

        let conserved = enforcer.enforce(&interpolated, &source).unwrap();

        assert!((sum(&conserved) - sum(&source)).abs() < 1e-12);
        assert!((energy(&conserved) - energy(&source)).abs() < 1e-12);
    }

    #[test]
    fn enforcement_preserves_identical_interface() {
        let enforcer = HybridCouplingConservationEnforcer::new(&geometry());
        let interpolated = Array3::from_shape_vec([2, 2, 1], vec![1.0, -2.0, 4.0, 8.0]).unwrap();

        let conserved = enforcer.enforce(&interpolated, &interpolated).unwrap();

        assert_eq!(conserved, interpolated);
    }

    /// A 1e-3 Pa variation on a 1e6 Pa mean (relative 1e-9) and a 1e-7 Pa
    /// trace both survive an exact transfer. Before the relative floor and the
    /// centred numerator, the first was wiped by `Σs² − N·m²` cancellation and
    /// the second flattened to its mean under the absolute 1e-10 Pa² floor.
    #[test]
    fn enforcement_is_unit_scale_invariant() {
        let enforcer = HybridCouplingConservationEnforcer::new(&geometry());
        let shape = [1, 3, 4];
        let pattern = Array3::from_shape_fn(shape, |[_, j, k]| ((5 * j + 3 * k) % 7) as f64);
        for (mean, variation) in [(1.0e6, 1.0e-3), (0.0, 1.0e-7), (0.0, 1.0e3)] {
            let trace = pattern.mapv(|x| mean + variation * x);
            let conserved = enforcer.enforce(&trace, &trace).unwrap();
            for (got, want) in conserved.iter().zip(trace.iter()) {
                assert!(
                    (got - want).abs() <= 1.0e-6 * variation,
                    "mean {mean}, variation {variation}: {want} -> {got}"
                );
            }
        }
        // Rescaling both traces rescales the result.
        let interpolated = Array3::from_shape_vec([2, 2, 1], vec![1.0, 2.0, 4.0, 8.0]).unwrap();
        let source = Array3::from_shape_vec([2, 2, 1], vec![3.0, 5.0, 6.0, 10.0]).unwrap();
        let unit = enforcer.enforce(&interpolated, &source).unwrap();
        let lambda = 1.0e-9;
        let scaled = enforcer
            .enforce(
                &interpolated.mapv(|x| lambda * x),
                &source.mapv(|x| lambda * x),
            )
            .unwrap();
        for (got, want) in scaled.iter().zip(unit.iter()) {
            assert!((got - lambda * want).abs() <= 1.0e-12 * lambda * want.abs());
        }
    }

    #[test]
    fn enforcement_rejects_shape_mismatch() {
        let enforcer = HybridCouplingConservationEnforcer::new(&geometry());
        let interpolated = Array3::zeros((2, 2, 1));
        let target = Array3::zeros((2, 1, 1));

        let error = enforcer.enforce(&interpolated, &target).unwrap_err();

        assert!(format!("{error}").contains("Dimension mismatch"));
    }
}

/// Conservation metrics
#[derive(Debug, Clone)]
pub struct HybridConservationMetrics {
    /// Mass conservation error
    pub mass_error: f64,
    /// Momentum conservation error (x, y, z)
    pub momentum_error: (f64, f64, f64),
    /// Energy conservation error
    pub energy_error: f64,
}
