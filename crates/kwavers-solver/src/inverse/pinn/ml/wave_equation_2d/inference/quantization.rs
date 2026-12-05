use super::types::{ActivationType, QuantizedNetwork};
use crate::inverse::pinn::ml::wave_equation_2d::model::PinnWave2D;
use kwavers_core::error::KwaversResult;

#[derive(Debug)]
pub struct WaveQuantizer2D;

impl WaveQuantizer2D {
    /// Extract layer sizes from the PINN model.
    pub fn extract_layer_sizes<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default>(
        pinn: &PinnWave2D<B>,
    ) -> Vec<usize> {
        let mut sizes = Vec::with_capacity(pinn.hidden_layers.len() + 3);
        sizes.push(3); // Coordinate input: (x, y, t)
        sizes.push(pinn.input_layer.weight.tensor.shape()[0]);

        for layer in &pinn.hidden_layers {
            sizes.push(layer.weight.tensor.shape()[0]);
        }
        sizes.push(1); // Output layer
        sizes
    }

    /// Extract one tanh per hidden projection, followed by a linear output.
    pub fn extract_activations<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default>(
        pinn: &PinnWave2D<B>,
    ) -> Vec<ActivationType> {
        let mut activations = vec![ActivationType::Tanh; pinn.hidden_layers.len() + 1];
        activations.push(ActivationType::Linear);
        activations
    }

    /// Quantize network weights and biases
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn quantize_network<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default>(
        pinn: &PinnWave2D<B>,
        layer_sizes: &[usize],
        activations: &[ActivationType],
    ) -> KwaversResult<QuantizedNetwork>
    where
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let mut weights = Vec::new();
        let mut weight_scales = Vec::new();
        let mut biases = Vec::new();
        let mut bias_scales = Vec::new();

        // Input layer
        let (w_quant, w_scale) = Self::quantize_tensor(&pinn.input_layer.weight.tensor)?;
        weights.push(w_quant);
        weight_scales.push(w_scale);

        if let Some(bias) = &pinn.input_layer.bias {
            let (b_quant, b_scale) = Self::quantize_tensor(&bias.tensor)?;
            biases.push(b_quant);
            bias_scales.push(b_scale);
        } else {
            biases.push(vec![0; layer_sizes[1]]);
            bias_scales.push(1.0);
        }

        // Hidden layers
        for (i, layer) in pinn.hidden_layers.iter().enumerate() {
            let (w_quant, w_scale) = Self::quantize_tensor(&layer.weight.tensor)?;
            weights.push(w_quant);
            weight_scales.push(w_scale);

            if let Some(bias) = &layer.bias {
                let (b_quant, b_scale) = Self::quantize_tensor(&bias.tensor)?;
                biases.push(b_quant);
                bias_scales.push(b_scale);
            } else {
                biases.push(vec![0; layer_sizes[i + 2]]);
                bias_scales.push(1.0);
            }
        }

        // Output layer
        let (w_quant, w_scale) = Self::quantize_tensor(&pinn.output_layer.weight.tensor)?;
        weights.push(w_quant);
        weight_scales.push(w_scale);

        if let Some(bias) = &pinn.output_layer.bias {
            let (b_quant, b_scale) = Self::quantize_tensor(&bias.tensor)?;
            biases.push(b_quant);
            bias_scales.push(b_scale);
        } else {
            biases.push(vec![0; layer_sizes.last().cloned().unwrap_or(1)]);
            bias_scales.push(1.0);
        }

        Ok(QuantizedNetwork {
            weights,
            weight_scales,
            biases,
            bias_scales,
            layer_sizes: layer_sizes.to_vec(),
            activations: activations.to_vec(),
        })
    }

    fn quantize_tensor<B: coeus_ops::BackendOps<f32> + Default>(
        tensor: &coeus_tensor::Tensor<f32, B>,
    ) -> KwaversResult<(Vec<i8>, f32)>
    where
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let values = tensor.as_slice();

        if values.is_empty() {
            return Ok((Vec::new(), 1.0));
        }

        let max_magnitude = values
            .iter()
            .fold(0.0_f32, |maximum, &value| maximum.max(value.abs()));
        let scale = if max_magnitude > 0.0 {
            max_magnitude / 127.0
        } else {
            0.0
        };

        let quantized: Vec<i8> = values
            .iter()
            .map(|&v| {
                if scale > 0.0 {
                    (v / scale).round().clamp(-127.0, 127.0) as i8
                } else {
                    0
                }
            })
            .collect();

        Ok((quantized, scale))
    }
}

#[cfg(test)]
mod tests {
    use super::WaveQuantizer2D;
    use crate::inverse::pinn::ml::wave_equation_2d::inference::{
        ActivationType, RealTimePINNInference,
    };
    use crate::inverse::pinn::ml::wave_equation_2d::{PinnConfig2D, PinnWave2D};
    use coeus_autograd::Var;
    use coeus_core::SequentialBackend;
    use coeus_tensor::Tensor;
    use leto::Array1;

    #[test]
    fn extracted_layout_matches_every_pinn_projection_and_activation() {
        let pinn = PinnWave2D::<SequentialBackend>::new(PinnConfig2D {
            hidden_layers: vec![4, 5],
            ..PinnConfig2D::default()
        })
        .expect("non-empty hidden layer layout");

        assert_eq!(
            WaveQuantizer2D::extract_layer_sizes(&pinn),
            vec![3, 4, 5, 1]
        );
        assert_eq!(
            WaveQuantizer2D::extract_activations(&pinn),
            vec![
                ActivationType::Tanh,
                ActivationType::Tanh,
                ActivationType::Linear,
            ]
        );
    }

    fn unit_path_pinn(hidden_layers: Vec<usize>) -> PinnWave2D<SequentialBackend> {
        let mut pinn = PinnWave2D::new(PinnConfig2D {
            hidden_layers,
            ..PinnConfig2D::default()
        })
        .unwrap();
        // The first channel carries x through every affine layer. Integer
        // weights and zero biases are exactly represented by the quantizer.
        let parameters = pinn
            .parameters()
            .iter()
            .enumerate()
            .map(|(index, parameter)| {
                let shape = parameter.tensor.shape();
                let mut values = vec![0.0; shape.iter().product()];
                if index % 2 == 0 {
                    values[0] = 1.0;
                }
                Var::new(
                    Tensor::from_slice_on(shape.to_vec(), &values, &SequentialBackend).unwrap(),
                    false,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        pinn.load_parameters(&parameters);
        pinn
    }

    #[test]
    fn pinn_activation_2d_applies_tanh_with_a_single_hidden_width() {
        let pinn = unit_path_pinn(vec![1]);
        let x = Array1::from_vec(2, vec![0.5_f64, 1.25]).unwrap();
        let zeros = Array1::zeros(2);

        for (&actual, &coordinate) in pinn
            .predict(&x, &zeros, &zeros)
            .unwrap()
            .iter()
            .zip(x.iter())
        {
            assert!(
                (actual - coordinate.tanh()).abs() < 1e-6,
                "x={coordinate}: expected tanh(x), got {actual}"
            );
        }
    }

    #[test]
    fn pinn_activation_quantized_matches_float_with_single_and_expanding_widths() {
        let x = [0.5_f32, 1.25];
        let zeros = [0.0_f32; 2];
        let x_f64 = Array1::from_vec(2, x.into_iter().map(f64::from).collect()).unwrap();
        let zeros_f64 = Array1::zeros(2);

        for widths in [vec![4, 5], vec![1]] {
            let activated_layers = widths.len();
            let pinn = unit_path_pinn(widths);
            let float = pinn.predict(&x_f64, &zeros_f64, &zeros_f64).unwrap();
            let mut engine = RealTimePINNInference::new(pinn).unwrap();
            let (quantized, _) = engine.predict_realtime(&x, &zeros, &zeros).unwrap();

            for ((&actual, &reference), coordinate) in quantized.iter().zip(float.iter()).zip(x) {
                let expected = (0..activated_layers).fold(coordinate, |value, _| value.tanh());
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "x={coordinate}: quantized model with {activated_layers} tanh layers produced {actual}, expected {expected}"
                );
                assert!((f64::from(actual) - reference).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn symmetric_quantization_preserves_signed_values_with_half_step_error() {
        let values = [-3.0_f32, -0.2, 1.0, 2.5];
        let backend = SequentialBackend;
        let tensor = Tensor::from_slice_on([values.len()], &values, &backend)
            .expect("invariant: slice construction");
        let (quantized, scale) =
            WaveQuantizer2D::quantize_tensor(&tensor).expect("finite tensor must quantize");
        let rounding_bound =
            scale * 0.5 + values.iter().fold(0.0_f32, |m, v| m.max(v.abs())) * f32::EPSILON;

        for (&original, &encoded) in values.iter().zip(&quantized) {
            let reconstructed = encoded as f32 * scale;
            assert!((reconstructed - original).abs() <= rounding_bound);
        }
    }
}
