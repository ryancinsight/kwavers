use super::super::config::PinnConfig;
use super::core::PinnWave1D;
use crate::inverse::pinn::be;
use coeus_autograd::Var;
use coeus_core::MoiraiBackend;
use kwavers_core::error::KwaversResult;
use kwavers_core::test_support::assert_invalid_input;
use leto::Array1;

type TestBackend = MoiraiBackend;

fn array1(values: Vec<f64>) -> Array1<f64> {
    Array1::from_vec(values.len(), values).expect("valid 1D test vector")
}

#[test]
fn test_pinn_creation() {
    let config = PinnConfig::default();
    let result = PinnWave1D::<TestBackend>::new(config);
    let _pinn = result.unwrap();
}

#[test]
fn test_pinn_invalid_config_empty_layers() {
    let config = PinnConfig {
        hidden_layers: vec![],
        ..Default::default()
    };
    let result = PinnWave1D::<TestBackend>::new(config);
    assert_invalid_input(result, "Must have at least one hidden layer");
}

#[test]
fn test_pinn_forward_pass() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x = be(Var::new(
        be(coeus_tensor::Tensor::from_slice_on(
            vec![1, 1],
            &[0.5f32],
            &backend,
        ))?,
        false,
    ))?;
    let t = be(Var::new(
        be(coeus_tensor::Tensor::from_slice_on(
            vec![1, 1],
            &[0.1f32],
            &backend,
        ))?,
        false,
    ))?;

    let u = pinn.forward(&x, &t).expect("1D forward");

    assert_eq!(u.tensor.shape(), &[1, 1]);
    let u_val = u.tensor.as_slice()[0];
    assert!(u_val.is_finite());

    Ok(())
}

#[test]
fn test_pinn_forward_pass_batch() -> KwaversResult<()> {
    let backend = TestBackend::default();
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x = be(Var::new(
        be(coeus_tensor::Tensor::from_slice_on(
            vec![3, 1],
            &[0.0f32, 0.5, 1.0],
            &backend,
        ))?,
        false,
    ))?;
    let t = be(Var::new(
        be(coeus_tensor::Tensor::from_slice_on(
            vec![3, 1],
            &[0.0f32, 0.1, 0.2],
            &backend,
        ))?,
        false,
    ))?;

    let u = pinn.forward(&x, &t).expect("1D batch forward");
    assert_eq!(u.tensor.shape(), &[3, 1]);

    for &val in u.tensor.as_slice() {
        assert!(val.is_finite());
    }

    Ok(())
}

#[test]
fn test_pinn_predict() {
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x = array1(vec![0.0, 0.5, 1.0]);
    let t = array1(vec![0.0, 0.1, 0.2]);

    let result = pinn.predict(&x, &t);

    let u = result.unwrap();
    assert_eq!(u.shape(), [3, 1]);
    for &val in u.iter() {
        assert!(val.is_finite());
    }
}

#[test]
fn test_pinn_predict_mismatched_lengths() {
    let config = PinnConfig {
        hidden_layers: vec![10, 10],
        ..Default::default()
    };
    let pinn = PinnWave1D::<TestBackend>::new(config).unwrap();

    let x = array1(vec![0.0, 0.5]);
    let t = array1(vec![0.0, 0.1, 0.2]);

    let result = pinn.predict(&x, &t);
    assert_invalid_input(result, "x and t must have same length");
}

#[test]
fn pinn_activation_1d_applies_tanh_with_a_single_hidden_width() -> KwaversResult<()> {
    let mut pinn = PinnWave1D::<TestBackend>::new(PinnConfig {
        hidden_layers: vec![1],
        ..Default::default()
    })?;

    // Input weight and output weight both pass through x. All biases are zero.
    let backend = TestBackend::default();
    let fixed = [&[1.0_f32, 0.0][..], &[0.0], &[1.0], &[0.0]];
    let parameters = pinn
        .parameters()
        .iter()
        .zip(fixed)
        .map(|(parameter, values)| {
            be(Var::new(
                be(coeus_tensor::Tensor::from_slice_on(
                    parameter.tensor.shape().to_vec(),
                    values,
                    &backend,
                ))?,
                false,
            ))
        })
        .collect::<KwaversResult<Vec<_>>>()?;
    pinn.load_parameters(&parameters);

    let x = array1(vec![0.5, 1.25]);
    let t = array1(vec![0.0, 0.0]);
    let prediction = pinn.predict(&x, &t)?;
    for (&actual, &coordinate) in prediction.iter().zip(x.iter()) {
        assert!(
            (actual - coordinate.tanh()).abs() < 1e-6,
            "x={coordinate}: expected tanh(x), got {actual}"
        );
    }
    Ok(())
}
