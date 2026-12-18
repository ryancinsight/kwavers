use super::domain::AcousticWaveDomain;
use super::types::{AcousticBoundarySpec, AcousticProblemType, PinnAcousticBoundaryType};
use crate::inverse::pinn::ml::physics::{BoundaryPosition, SimulationPhysicsDomain};
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use std::collections::HashMap;

type B = coeus_core::MoiraiBackend;

#[test]
fn test_acoustic_wave_domain_creation() {
    let domain = AcousticWaveDomain::new(
        AcousticProblemType::Linear,
        SOUND_SPEED_WATER_SIM, // m/s (typical for soft tissue)
        1000.0,                // kg/m³ (water density)
        None,                  // No nonlinearity
    );

    assert_eq!(
        <AcousticWaveDomain as SimulationPhysicsDomain<B>>::domain_name(&domain),
        "acoustic_wave"
    );
    assert_eq!(domain.wave_speed(), SOUND_SPEED_WATER_SIM);
    assert_eq!(domain.density(), DENSITY_WATER_NOMINAL);
    assert!(domain.nonlinearity_coefficient().is_none());
    assert!(<AcousticWaveDomain as SimulationPhysicsDomain<B>>::supports_coupling(&domain));
}

#[test]
fn test_nonlinear_acoustic_domain() {
    let domain = AcousticWaveDomain::new(
        AcousticProblemType::Nonlinear,
        SOUND_SPEED_WATER_SIM,
        1000.0,
        Some(3.5), // Typical β for water
    );

    assert_eq!(domain.problem_type, AcousticProblemType::Nonlinear);
    assert_eq!(domain.nonlinearity_coefficient(), Some(3.5));
}

#[test]
fn test_boundary_conditions() {
    let mut domain = AcousticWaveDomain::new(
        AcousticProblemType::Linear,
        SOUND_SPEED_WATER_SIM,
        1000.0,
        None,
    );

    domain.add_boundary_condition(AcousticBoundarySpec {
        position: BoundaryPosition::Top,
        condition_type: PinnAcousticBoundaryType::SoundSoft,
        parameters: HashMap::new(),
    });

    let bcs = <AcousticWaveDomain as SimulationPhysicsDomain<B>>::boundary_conditions(&domain);
    assert_eq!((bcs.len()), 1);
    assert!(!bcs.is_empty());
}

#[test]
fn test_validation_metrics() {
    let domain = AcousticWaveDomain::new(
        AcousticProblemType::Linear,
        SOUND_SPEED_WATER_SIM,
        1000.0,
        None,
    );

    let metrics = <AcousticWaveDomain as SimulationPhysicsDomain<B>>::validation_metrics(&domain);
    assert_eq!((metrics.len()), 3);
    assert_eq!(metrics[0].name, "wave_speed_accuracy");
    assert_eq!(metrics[1].name, "energy_conservation");
    assert_eq!(metrics[2].name, "nonlinearity_error");
}

#[test]
fn test_coupling_interfaces() {
    let domain = AcousticWaveDomain::new(
        AcousticProblemType::Linear,
        SOUND_SPEED_WATER_SIM,
        1000.0,
        None,
    );

    let interfaces =
        <AcousticWaveDomain as SimulationPhysicsDomain<B>>::coupling_interfaces(&domain);
    assert_eq!((interfaces.len()), 2);
    assert_eq!(interfaces[0].name, "acoustic_solid");
    assert_eq!(interfaces[1].name, "acoustic_thermal");
}

mod residual {
    use super::super::domain::AcousticWaveDomain;
    use super::super::types::AcousticProblemType;
    use super::B;
    use crate::inverse::pinn::be;
    use crate::inverse::pinn::ml::autodiff_utils::test_support::{
        coordinate, gradients_vanish, zero_gradients,
    };
    use crate::inverse::pinn::ml::physics::{PinnDomainPhysicsParameters, SimulationPhysicsDomain};
    use crate::inverse::pinn::ml::wave_equation_2d::model::residual_tests::plane_wave_2d;
    use kwavers_core::error::KwaversResult;
    use std::collections::HashMap;

    const K: [f32; 2] = [2.4, -1.8];
    const X: [f32; 5] = [0.03, 0.41, 0.77, 0.95, 0.26];
    const Y: [f32; 5] = [0.12, 0.88, 0.50, 0.07, 0.63];
    const T: [f32; 5] = [0.0, 0.35, 0.71, 0.98, 0.16];

    fn no_overrides() -> PinnDomainPhysicsParameters {
        PinnDomainPhysicsParameters {
            material_properties: HashMap::new(),
            boundary_values: HashMap::new(),
            initial_values: HashMap::new(),
            domain_params: HashMap::new(),
        }
    }

    /// Residual of `p = tanh(k·x − c|k|t)`, which solves `p_tt = c²∇²p`.
    fn residual(domain: &AcousticWaveDomain, c: f32, t: &[f32]) -> KwaversResult<Vec<f32>> {
        let model = plane_wave_2d(K, c)?;
        let r = <AcousticWaveDomain as SimulationPhysicsDomain<B>>::pde_residual(
            domain,
            &model,
            &coordinate(&X)?,
            &coordinate(&Y)?,
            &coordinate(t)?,
            &no_overrides(),
        )?;
        Ok(r.tensor.as_slice().to_vec())
    }

    /// kwavers #1448: the linear residual of an exact plane wave vanishes
    /// relative to `c²k²` (the former first-derivative operator did not).
    #[test]
    fn linear_residual_vanishes_for_exact_plane_wave() -> KwaversResult<()> {
        let c = 343.0_f32;
        let domain = AcousticWaveDomain::new(AcousticProblemType::Linear, f64::from(c), 1.2, None);
        let scale = c * c * (K[0] * K[0] + K[1] * K[1]);
        let t: Vec<f32> = T.iter().map(|t| t / c).collect();
        let worst = residual(&domain, c, &t)?
            .iter()
            .fold(0.0_f32, |m, r| m.max(r.abs()));
        assert!(
            worst / scale < 1e-2,
            "residual / (c²k²) = {}",
            worst / scale
        );
        Ok(())
    }

    /// kwavers #1448: the Westervelt term is `β/(ρ₀c²)·2(p_t² + p·p_tt)`
    /// with a true `p_tt`, not `p_t` in its place.
    #[test]
    fn westervelt_term_uses_true_second_time_derivative() -> KwaversResult<()> {
        let (c, rho, beta) = (1.0_f32, 1.0, 0.5);
        let domain = AcousticWaveDomain::new(
            AcousticProblemType::Nonlinear,
            f64::from(c),
            rho,
            Some(beta),
        );
        let got = residual(&domain, c, &T)?;
        let omega = c * (K[0] * K[0] + K[1] * K[1]).sqrt();
        for (row, r) in got.iter().enumerate() {
            let p = (K[0] * X[row] + K[1] * Y[row] - omega * T[row]).tanh();
            let sech2 = 1.0 - p * p;
            let (p_t, p_tt) = (-omega * sech2, -2.0 * omega * omega * p * sech2);
            let expected = -(beta as f32) / (rho as f32 * c * c) * 2.0 * (p_t * p_t + p * p_tt);
            assert!(
                (r - expected).abs() < 1e-2 * omega * omega,
                "row {row}: {r} vs {expected}"
            );
        }
        Ok(())
    }

    /// kwavers #1448: the residual back-propagates into the network weights.
    #[test]
    fn residual_gradient_reaches_weights() -> KwaversResult<()> {
        let domain = AcousticWaveDomain::new(AcousticProblemType::Linear, 1.0, 1.0, None);
        let model = plane_wave_2d(K, 1.3)?;
        let params = model.parameters();
        zero_gradients(&params)?;
        let r = <AcousticWaveDomain as SimulationPhysicsDomain<B>>::pde_residual(
            &domain,
            &model,
            &coordinate(&X)?,
            &coordinate(&Y)?,
            &coordinate(&T)?,
            &no_overrides(),
        )?;
        assert!(
            gradients_vanish(&params),
            "residual evaluation accumulated gradients"
        );
        be(be(coeus_autograd::sum(&be(coeus_autograd::mul(&r, &r))?))?.backward())?;
        assert!(
            !gradients_vanish(&params),
            "residual produced no weight gradient"
        );
        Ok(())
    }
}
