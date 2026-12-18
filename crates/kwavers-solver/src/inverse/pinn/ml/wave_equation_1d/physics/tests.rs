use super::*;
use crate::inverse::pinn::be;
use crate::inverse::pinn::ml::wave_equation_1d::config::PinnConfig;
use coeus_core::MoiraiBackend;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::error::KwaversResult;

type TestBackend = MoiraiBackend;

fn var2(vals: &[f32], backend: TestBackend) -> KwaversResult<Var<f32, TestBackend>> {
    let n = vals.len();
    be(Var::new(
        be(coeus_tensor::Tensor::from_slice_on(
            vec![n, 1],
            vals,
            &backend,
        ))?,
        false,
    ))
}

#[test]
fn test_pde_residual_computation() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![20, 20],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x = var2(&[0.5], backend)?;
    let t = var2(&[0.1], backend)?;

    let residual = pinn
        .compute_pde_residual(&x, &t, 343.0)
        .expect("1D PDE residual");

    assert_eq!(residual.tensor.shape(), &[1, 1]);
    assert!(residual.tensor.as_slice()[0].is_finite());
    Ok(())
}

#[test]
fn test_pde_residual_batch() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![15, 15],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x = var2(&[0.0, 0.5, 1.0], backend)?;
    let t = var2(&[0.0, 0.1, 0.2], backend)?;

    let residual = pinn
        .compute_pde_residual(&x, &t, 343.0)
        .expect("1D PDE residual");

    assert_eq!(residual.tensor.shape(), &[3, 1]);
    for &val in residual.tensor.as_slice() {
        assert!(val.is_finite());
    }
    Ok(())
}

#[test]
fn test_physics_loss_computation() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x_data = var2(&[0.5, 0.6], backend)?;
    let t_data = var2(&[0.1, 0.2], backend)?;
    let u_data = var2(&[0.3, 0.4], backend)?;

    let x_colloc = var2(&[0.0, 0.5, 1.0], backend)?;
    let t_colloc = var2(&[0.0, 0.1, 0.2], backend)?;

    let x_bc = var2(&[-1.0, 1.0], backend)?;
    let t_bc = var2(&[0.0, 0.0], backend)?;
    let u_bc = var2(&[0.0, 0.0], backend)?;

    let (total, data, pde, bc) = pinn
        .compute_physics_loss(
            &x_data,
            &t_data,
            &u_data,
            &x_colloc,
            &t_colloc,
            &x_bc,
            &t_bc,
            &u_bc,
            343.0,
            LossWeights::default(),
        )
        .expect("1D physics loss");

    assert_eq!(total.tensor.shape(), &[1]);
    assert_eq!(data.tensor.shape(), &[1]);
    assert_eq!(pde.tensor.shape(), &[1]);
    assert_eq!(bc.tensor.shape(), &[1]);

    let total_val = total.tensor.as_slice()[0];
    let data_val = data.tensor.as_slice()[0];
    let pde_val = pde.tensor.as_slice()[0];
    let bc_val = bc.tensor.as_slice()[0];

    assert!(total_val.is_finite());
    assert!(data_val.is_finite());
    assert!(pde_val.is_finite());
    assert!(bc_val.is_finite());

    assert!(total_val >= 0.0);
    Ok(())
}

#[test]
fn test_physics_loss_weighting() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x_data = var2(&[0.5], backend)?;
    let t_data = var2(&[0.1], backend)?;
    let u_data = var2(&[0.3], backend)?;

    let x_colloc = var2(&[0.5], backend)?;
    let t_colloc = var2(&[0.1], backend)?;

    let x_bc = var2(&[-1.0], backend)?;
    let t_bc = var2(&[0.0], backend)?;
    let u_bc = var2(&[0.0], backend)?;

    let weights_balanced = LossWeights {
        data: 1.0,
        pde: 1.0,
        boundary: 1.0,
    };
    let weights_data_heavy = LossWeights {
        data: 10.0,
        pde: 1.0,
        boundary: 1.0,
    };

    let (total_balanced, _, _, _) = pinn
        .compute_physics_loss(
            &x_data,
            &t_data,
            &u_data,
            &x_colloc,
            &t_colloc,
            &x_bc,
            &t_bc,
            &u_bc,
            343.0,
            weights_balanced,
        )
        .expect("1D balanced physics loss");

    let (total_data_heavy, _, _, _) = pinn
        .compute_physics_loss(
            &x_data,
            &t_data,
            &u_data,
            &x_colloc,
            &t_colloc,
            &x_bc,
            &t_bc,
            &u_bc,
            343.0,
            weights_data_heavy,
        )
        .expect("1D weighted physics loss");

    let balanced_val = total_balanced.tensor.as_slice()[0];
    let data_heavy_val = total_data_heavy.tensor.as_slice()[0];

    assert!(balanced_val.is_finite());
    assert!(data_heavy_val.is_finite());
    Ok(())
}

#[test]
fn test_pde_residual_different_wave_speeds() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x = var2(&[0.5], backend)?;
    let t = var2(&[0.1], backend)?;

    let residual_343 = pinn
        .compute_pde_residual(&x, &t, 343.0)
        .expect("1D PDE residual");
    let residual_1500 = pinn
        .compute_pde_residual(&x, &t, SOUND_SPEED_WATER_SIM)
        .expect("1D PDE residual");

    assert!(residual_343.tensor.as_slice()[0].is_finite());
    assert!(residual_1500.tensor.as_slice()[0].is_finite());
    Ok(())
}

#[test]
fn test_loss_components_non_negative() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x_data = var2(&[0.5], backend)?;
    let t_data = var2(&[0.1], backend)?;
    let u_data = var2(&[0.0], backend)?;

    let x_colloc = var2(&[0.5], backend)?;
    let t_colloc = var2(&[0.1], backend)?;

    let x_bc = var2(&[0.0], backend)?;
    let t_bc = var2(&[0.0], backend)?;
    let u_bc = var2(&[0.0], backend)?;

    let (total, data, pde, bc) = pinn
        .compute_physics_loss(
            &x_data,
            &t_data,
            &u_data,
            &x_colloc,
            &t_colloc,
            &x_bc,
            &t_bc,
            &u_bc,
            343.0,
            LossWeights::default(),
        )
        .expect("1D physics loss");

    assert!(total.tensor.as_slice()[0] >= 0.0);
    assert!(data.tensor.as_slice()[0] >= 0.0);
    assert!(pde.tensor.as_slice()[0] >= 0.0);
    assert!(bc.tensor.as_slice()[0] >= 0.0);
    Ok(())
}

#[test]
fn test_backward_compatibility_with_autodiff() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x_data = var2(&[0.5], backend)?;
    let t_data = var2(&[0.1], backend)?;
    let u_data = var2(&[0.0], backend)?;

    let x_colloc = var2(&[0.5], backend)?;
    let t_colloc = var2(&[0.1], backend)?;

    let x_bc = var2(&[0.0], backend)?;
    let t_bc = var2(&[0.0], backend)?;
    let u_bc = var2(&[0.0], backend)?;

    let (total, _, _, _) = pinn
        .compute_physics_loss(
            &x_data,
            &t_data,
            &u_data,
            &x_colloc,
            &t_colloc,
            &x_bc,
            &t_bc,
            &u_bc,
            343.0,
            LossWeights::default(),
        )
        .expect("1D physics loss");

    total.backward().expect("1D physics loss backward");
    Ok(())
}

#[test]
fn test_large_batch_stability() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let n = 100;
    let x_vals: Vec<f32> = (0..n).map(|i| (i as f32) / (n as f32)).collect();
    let t_vals: Vec<f32> = (0..n).map(|i| (i as f32) / (n as f32) * 0.5).collect();

    let x = var2(&x_vals, backend)?;
    let t = var2(&t_vals, backend)?;

    let residual = pinn
        .compute_pde_residual(&x, &t, 343.0)
        .expect("1D PDE residual");

    assert_eq!(residual.tensor.shape(), &[n, 1]);
    for &val in residual.tensor.as_slice() {
        assert!(val.is_finite());
    }
    Ok(())
}

#[test]
fn test_zero_boundary_conditions() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x_bc = var2(&[-1.0, 1.0], backend)?;
    let t_bc = var2(&[0.0, 0.0], backend)?;
    let u_bc = var2(&[0.0, 0.0], backend)?;

    let u_pred = pinn.forward(&x_bc, &t_bc).expect("1D boundary forward");
    let diff = be(coeus_autograd::sub(&u_pred, &u_bc))?;
    let bc_loss = be(coeus_autograd::mean(&be(coeus_autograd::mul(
        &diff, &diff,
    ))?))?;

    let bc_val = bc_loss.tensor.as_slice()[0];
    assert!(bc_val.is_finite());
    assert!(bc_val >= 0.0);

    Ok(())
}

/// A one-neuron network carrying the exact d'Alembert wave
/// `u = tanh(k(x − ct))`.
fn travelling_wave(k: f32, c: f32) -> KwaversResult<PinnWave1D<TestBackend>> {
    use crate::inverse::pinn::ml::autodiff_utils::test_support::plane_wave_parameters;
    let mut pinn = PinnWave1D::<TestBackend>::new(PinnConfig {
        hidden_layers: vec![1],
        ..Default::default()
    })?;
    pinn.load_parameters(&plane_wave_parameters(&[k, -k * c], &[1.0])?);
    Ok(pinn)
}

/// kwavers #1445: the residual of an exact solution vanishes relative to
/// `c²k²`. The former operator `u_t − c²u_x` left `k c (1 + c) sech²`.
#[test]
fn test_exact_travelling_wave_has_zero_residual() -> KwaversResult<()> {
    use crate::inverse::pinn::ml::autodiff_utils::test_support::{coordinate, max_abs};
    let (k, c) = (2.0_f32, 343.0_f32);
    let pinn = travelling_wave(k, c)?;
    let x = coordinate(&[0.05, 0.31, 0.62, 0.88, 0.47])?;
    let t = coordinate(&[0.0, 4.0e-4, 1.1e-3, 1.9e-3, 7.0e-4])?;
    let residual = pinn.compute_pde_residual(&x, &t, f64::from(c))?;
    let relative = max_abs(&residual) / (c * c * k * k);
    assert!(relative < 1e-2, "residual / (c²k²) = {relative}");
    Ok(())
}

/// kwavers #1445: computing the residual leaves the weight gradients
/// untouched, and `pde_loss` back-propagates into them.
#[test]
fn test_pde_loss_gradient_reaches_weights() -> KwaversResult<()> {
    use crate::inverse::pinn::ml::autodiff_utils::test_support::{
        coordinate, gradients_vanish, zero_gradients,
    };
    let pinn = travelling_wave(2.0, 343.0)?;
    let x = coordinate(&[0.05, 0.31, 0.62])?;
    let t = coordinate(&[0.0, 4.0e-4, 1.1e-3])?;
    let params = pinn.parameters();
    zero_gradients(&params)?;
    let residual = pinn.compute_pde_residual(&x, &t, 300.0)?;
    assert!(
        gradients_vanish(&params),
        "residual evaluation accumulated gradients"
    );
    let loss = be(coeus_autograd::mean(&be(coeus_autograd::mul(
        &residual, &residual,
    ))?))?;
    be(loss.backward())?;
    assert!(
        !gradients_vanish(&params),
        "pde_loss produced no weight gradient"
    );
    Ok(())
}
