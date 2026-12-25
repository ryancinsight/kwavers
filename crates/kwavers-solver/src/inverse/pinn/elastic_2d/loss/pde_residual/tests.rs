use super::compute_elastic_wave_pde_residual;
use crate::inverse::pinn::be;
use crate::inverse::pinn::elastic_2d::config::Config;
use crate::inverse::pinn::elastic_2d::model::ElasticPINN2D;
use coeus_autograd::Var;
use kwavers_core::error::KwaversResult;

type B = coeus_core::MoiraiBackend;

fn var_col(backend: B, values: &[f32]) -> KwaversResult<Var<f32, B>> {
    be(Var::new(
        be(coeus_tensor::Tensor::from_slice_on(
            vec![values.len(), 1],
            values,
            &backend,
        ))?,
        false,
    ))
}

#[test]
fn test_residual_is_finite() -> KwaversResult<()> {
    let backend = B::default();
    let config = Config {
        hidden_layers: vec![8],
        ..Config::default()
    };
    let model = ElasticPINN2D::<B>::new(&config)?;

    let x = var_col(backend, &[0.1, 0.3])?;
    let y = var_col(backend, &[0.2, 0.4])?;
    let t = var_col(backend, &[0.05, 0.1])?;

    let (residual_x, residual_y) =
        compute_elastic_wave_pde_residual(&model, &x, &y, &t, 1000.0, 2.25e9, 0.0)?;

    for v in residual_x.tensor.as_slice() {
        assert!(v.is_finite(), "residual_x contains non-finite value: {v}");
    }
    for v in residual_y.tensor.as_slice() {
        assert!(v.is_finite(), "residual_y contains non-finite value: {v}");
    }
    Ok(())
}

/// Regression test for the weight-gradient-detachment defect discovered
/// during this migration (see `ml::autodiff_utils::second_order`'s
/// module-level weight-gradient contract): the PDE residual must backprop
/// into every network parameter, not just be a training-inert value.
#[test]
fn test_residual_gradient_reaches_network_weights() -> KwaversResult<()> {
    let backend = B::default();
    let config = Config {
        hidden_layers: vec![8],
        ..Config::default()
    };
    let model = ElasticPINN2D::<B>::new(&config)?;

    for p in model.parameters() {
        be(p.zero_grad())?;
    }

    let x = var_col(backend, &[0.1, 0.3])?;
    let y = var_col(backend, &[0.2, 0.4])?;
    let t = var_col(backend, &[0.05, 0.1])?;

    let (residual_x, residual_y) =
        compute_elastic_wave_pde_residual(&model, &x, &y, &t, 1000.0, 2.25e9, 5.0e8)?;

    let loss = be(coeus_autograd::add(
        &be(coeus_autograd::sum(&residual_x))?,
        &be(coeus_autograd::sum(&residual_y))?,
    ))?;
    loss.backward().expect("elastic residual backward");

    let any_param_has_nonzero_grad = model.parameters().iter().any(|p| {
        p.grad()
            .map(|g| g.as_slice().iter().any(|&v| v != 0.0))
            .unwrap_or(false)
    });
    assert!(
        any_param_has_nonzero_grad,
        "PDE residual loss produced zero gradient for every network parameter — \
         the physics loss term is training-inert"
    );
    Ok(())
}

/// Exact plane P- and S-waves `u = p̂ tanh(k·x − ωt)` must leave a residual
/// ≈ 0 relative to `(λ+2μ)k²` (kwavers #1444). With `(λ + 2μ)∇(∇·u)` the
/// P-wave left `μk²u` (15 % here); S-waves are divergence-free either way.
#[test]
fn test_exact_plane_waves_satisfy_navier_equation() -> KwaversResult<()> {
    use crate::inverse::pinn::ml::autodiff_utils::test_support::{
        coordinate, max_abs, plane_wave_parameters,
    };
    let (rho, lambda, mu) = (1000.0_f64, 2.25e9_f64, 5.0e8_f64);
    let (n, k) = ([0.6_f32, 0.8], 3.0_f32);
    let c_p = ((lambda + 2.0 * mu) / rho).sqrt() as f32;
    let c_s = (mu / rho).sqrt() as f32;
    let x = coordinate(&[0.05, 0.42, 0.81, 0.27, 0.66])?;
    let y = coordinate(&[0.12, 0.93, 0.35, 0.58, 0.04])?;
    let t = coordinate(&[0.0, 1.5e-4, 3.0e-4, 0.8e-4, 2.2e-4])?;
    let scale = ((lambda + 2.0 * mu) as f32) * k * k;

    for (name, polarisation, speed) in [("P", n, c_p), ("S", [-n[1], n[0]], c_s)] {
        let mut model = ElasticPINN2D::<B>::new(&Config {
            hidden_layers: vec![1],
            ..Config::default()
        })?;
        let mut params = model.parameters();
        let wave = plane_wave_parameters(&[k * n[0], k * n[1], -k * speed], &polarisation)?;
        params.splice(0..4, wave);
        model.load_parameters(&params);

        let (rx, ry) = compute_elastic_wave_pde_residual(&model, &x, &y, &t, rho, lambda, mu)?;
        let worst = max_abs(&rx).max(max_abs(&ry)) / scale;
        assert!(worst < 1e-2, "{name}-wave residual / ((λ+2μ)k²) = {worst}");
    }
    Ok(())
}

/// Regression test for #1465: for inverse problems, the PDE residual must
/// backpropagate finite non-zero gradients into `model.lambda`, `model.mu`,
/// and `model.rho` (not detach them as `f64` constants).
#[test]
fn test_residual_gradient_reaches_inverse_material_parameters() -> KwaversResult<()> {
    let backend = B::default();
    let config = Config {
        hidden_layers: vec![8],
        ..Config::inverse_problem(2.25e9, 5.0e8, 1000.0)
    };
    let model = ElasticPINN2D::<B>::new(&config)?;

    for p in model.parameters() {
        be(p.zero_grad())?;
    }

    let x = var_col(backend, &[0.1, 0.3, 0.5])?;
    let y = var_col(backend, &[0.2, 0.4, 0.6])?;
    let t = var_col(backend, &[0.05, 0.1, 0.15])?;

    let (lambda, mu, rho) = model.material_parameters();
    let (residual_x, residual_y) =
        compute_elastic_wave_pde_residual(&model, &x, &y, &t, rho, lambda, mu)?;

    let loss = be(coeus_autograd::add(
        &be(coeus_autograd::sum(&be(coeus_autograd::mul(
            &residual_x,
            &residual_x,
        ))?))?,
        &be(coeus_autograd::sum(&be(coeus_autograd::mul(
            &residual_y,
            &residual_y,
        ))?))?,
    ))?;
    loss.backward().expect("elastic inverse residual backward");

    for (name, param) in [
        ("lambda", model.lambda.as_ref()),
        ("mu", model.mu.as_ref()),
        ("rho", model.rho.as_ref()),
    ] {
        let p = param.unwrap_or_else(|| panic!("inverse model missing {name}"));
        let grad = p
            .grad()
            .unwrap_or_else(|| panic!("inverse parameter {name} has no gradient"));
        let g = grad.as_slice()[0];
        assert!(
            g.is_finite() && g != 0.0,
            "inverse parameter {name} expected finite non-zero grad, got {g}"
        );
    }
    Ok(())
}
