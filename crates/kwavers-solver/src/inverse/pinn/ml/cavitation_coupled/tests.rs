//! Domain-level integration tests for [`CavitationCoupledDomain`].

use super::config::{CavitationCouplingConfig, CavitationCouplingType};
use super::domain::CavitationCoupledDomain;
use crate::inverse::pinn::ml::physics::SimulationPhysicsDomain;

type B = coeus_core::MoiraiBackend;

#[test]
fn test_cavitation_coupled_domain_creation() {
    let config = CavitationCouplingConfig::default();
    let domain: CavitationCoupledDomain<B> =
        CavitationCoupledDomain::new(config, CavitationCouplingType::Weak, vec![1e-2, 1e-2]);

    assert_eq!(domain.domain_name(), "cavitation_coupled");
    assert!(domain.supports_coupling());
    assert!(!domain.coupling_interfaces().is_empty());
}

#[test]
fn test_coupling_interfaces() {
    let config = CavitationCouplingConfig {
        multi_bubble_effects: true,
        ..Default::default()
    };
    let domain: CavitationCoupledDomain<B> = CavitationCoupledDomain::new(
        config,
        CavitationCouplingType::MultiBubble,
        vec![1e-2, 1e-2],
    );

    let interfaces = domain.coupling_interfaces();
    // Must have acoustic-bubble and multi-bubble Bjerknes interfaces.
    assert!((interfaces.len()) >= 2);

    assert!(interfaces
        .iter()
        .any(|i| i.name == "acoustic_bubble_coupling"));
    assert!(interfaces
        .iter()
        .any(|i| i.name == "multi_bubble_interactions"));
}

#[test]
fn test_loss_weights_by_coupling_type() {
    let config = CavitationCouplingConfig::default();

    let weak: CavitationCoupledDomain<B> = CavitationCoupledDomain::new(
        config.clone(),
        CavitationCouplingType::Weak,
        vec![1e-2, 1e-2],
    );
    let strong: CavitationCoupledDomain<B> = CavitationCoupledDomain::new(
        config.clone(),
        CavitationCouplingType::Strong,
        vec![1e-2, 1e-2],
    );

    let ww = weak.loss_weights();
    let sw = strong.loss_weights();

    // Weak coupling has higher boundary weight than strong (less coupled BCs dominate).
    assert!(
        ww.boundary_weight >= sw.boundary_weight,
        "weak bc_weight={} must be ≥ strong bc_weight={}",
        ww.boundary_weight,
        sw.boundary_weight
    );
}

fn silent_params() -> crate::inverse::pinn::ml::physics::PinnDomainPhysicsParameters {
    use std::collections::HashMap;
    crate::inverse::pinn::ml::physics::PinnDomainPhysicsParameters {
        material_properties: HashMap::new(),
        boundary_values: HashMap::new(),
        initial_values: HashMap::new(),
        domain_params: HashMap::new(),
    }
}

fn column(values: &[f32]) -> coeus_autograd::Var<f32, B> {
    let backend = B::default();
    let tensor = coeus_tensor::Tensor::from_slice_on(vec![values.len(), 1], values, &backend)
        .expect("column tensor");
    coeus_autograd::Var::new(tensor, false).expect("column var")
}

/// A bubble at its equilibrium radius in a silent field (P_ac = 0) is at
/// rest: gas, vapour, Laplace and ambient pressures balance, so the wall
/// acceleration residual vanishes. A perturbation gives
/// `R̈ = −P_ac / (ρ_l R_0)`, scaled by the coupling strength.
#[test]
fn cavitation_residual_vanishes_at_equilibrium_and_is_linear_in_drive() {
    let config = CavitationCouplingConfig::default();
    let coupling = config.coupling_strength;
    let rho = config.bubble_params.rho_liquid;
    let r0 = config.bubble_params.r0;
    let domain: CavitationCoupledDomain<B> =
        CavitationCoupledDomain::new(config, CavitationCouplingType::Weak, vec![1e-2, 1e-2]);

    let drive = [0.0_f32, 1.0e3, -2.5e4, 1.0e5];
    let pressure = column(&drive);
    let positions = column(&[0.0; 8]);
    let residual = domain
        .cavitation_residual(&pressure, &positions, &silent_params())
        .expect("residual");
    let values = residual.tensor.as_slice();

    for (&p_ac, &r) in drive.iter().zip(values) {
        let expected = -coupling * f64::from(p_ac) / (rho * r0);
        let tolerance = 1.0e-5 * expected.abs().max(1.0);
        assert!(
            (f64::from(r) - expected).abs() <= tolerance,
            "P_ac = {p_ac}: residual {r}, expected {expected}"
        );
    }
}

/// The nucleation detector uses the Blake amplitude of the configured
/// nucleus. For the default 5 µm air nucleus in water that amplitude is
/// about 104 kPa, so a 90 kPa rarefaction must not nucleate while a
/// 120 kPa rarefaction must.
#[test]
fn nucleation_uses_configured_blake_amplitude() {
    let config = CavitationCouplingConfig::default();
    let mut domain: CavitationCoupledDomain<B> =
        CavitationCoupledDomain::new(config, CavitationCouplingType::Weak, vec![1e-2, 1e-2]);

    let pressure = column(&[-9.0e4, -1.2e5, 1.2e5]);
    let x = column(&[0.1, 0.2, 0.3]);
    let y = column(&[0.0, 0.0, 0.0]);
    let sites = domain.detect_nucleation_sites(&pressure, &x, &y, None);

    assert_eq!(sites.len(), 1, "sites: {sites:?}");
    assert!((sites[0].0 - 0.2).abs() < 1e-6, "sites: {sites:?}");
}
