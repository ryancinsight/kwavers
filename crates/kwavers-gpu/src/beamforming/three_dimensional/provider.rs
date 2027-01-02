//! WGPU provider implementation for 3-D beamforming.

use super::delay_sum::{DelaySumGPU, DynamicFocusGPU};
use super::shaders;
use crate::backend::provider::map_hephaestus_error;
use hephaestus_core::{ComputeDeviceAcquisition, DeviceLimits, DevicePreference};
use hephaestus_wgpu::WgpuDevice;
use kwavers_analysis::signal_processing::beamforming::three_dimensional::{
    Beamforming3dApodizationWindow, BeamformingConfig3D, BeamformingGpuProvider,
};
use kwavers_core::error::KwaversResult;
use kwavers_solver::backend::traits::GpuProvider;
use leto::{Array3, Array4};

/// Hephaestus-backed WGPU implementation of the 3-D beamforming provider.
#[derive(Debug)]
pub struct WgpuBeamformingProvider {
    device: WgpuDevice,
    delay_sum_pipeline: wgpu::ComputePipeline,
    dynamic_focus_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    dynamic_focus_bind_group_layout: wgpu::BindGroupLayout,
}

impl WgpuBeamformingProvider {
    /// Acquire a WGPU device through Hephaestus and compile 3-D beamforming
    /// pipelines.
    ///
    /// # Errors
    ///
    /// `SystemError::GpuNotAvailable` when this host has no compatible
    /// accelerator adapter; a GPU error when a present adapter fails device
    /// creation or cannot satisfy the 512-invocation WGSL workgroup requirement.
    pub fn new() -> KwaversResult<Self> {
        let device = WgpuDevice::try_acquire_device(
            "kwavers-3d-beamforming-wgpu",
            DevicePreference::HighPerformance,
            &[],
            beamforming_required_limits(),
        )
        .map_err(|error| map_hephaestus_error("Hephaestus WGPU 3-D beamforming device", error))?;

        Self::from_device(device)
    }

    fn from_device(device: WgpuDevice) -> KwaversResult<Self> {
        let raw_device = device.device().as_ref();

        let delay_sum_shader = raw_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3D Delay-and-Sum Shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::BEAMFORMING_3D_SHADER.into()),
        });

        let dynamic_focus_shader = raw_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("3D Dynamic-Focus Shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::DYNAMIC_FOCUS_3D_SHADER.into()),
        });

        let bind_group_layout =
            raw_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("3D Beamforming Bind Group Layout"),
                entries: &[
                    storage_ro(0),
                    storage_rw(1),
                    uniform(2),
                    storage_ro(3),
                    storage_ro(4),
                    storage_ro(5),
                ],
            });

        let dynamic_focus_bind_group_layout =
            raw_device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Dynamic-Focus Bind Group Layout"),
                entries: &[
                    storage_ro(0),
                    storage_rw(1),
                    uniform(2),
                    storage_ro(3),
                    storage_ro(4),
                    storage_ro(5),
                    storage_ro(6),
                ],
            });

        let pipeline_layout = raw_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("3D Beamforming Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let dynamic_focus_pipeline_layout =
            raw_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Dynamic-Focus Pipeline Layout"),
                bind_group_layouts: &[Some(&dynamic_focus_bind_group_layout)],
                immediate_size: 0,
            });

        let delay_sum_pipeline =
            raw_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("3D Delay-and-Sum Pipeline"),
                layout: Some(&pipeline_layout),
                module: &delay_sum_shader,
                entry_point: Some("delay_and_sum_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let dynamic_focus_pipeline =
            raw_device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("3D Dynamic-Focus Pipeline"),
                layout: Some(&dynamic_focus_pipeline_layout),
                module: &dynamic_focus_shader,
                entry_point: Some("dynamic_focus_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        Ok(Self {
            device,
            delay_sum_pipeline,
            dynamic_focus_pipeline,
            bind_group_layout,
            dynamic_focus_bind_group_layout,
        })
    }
}

impl BeamformingGpuProvider for WgpuBeamformingProvider {
    fn provider_kind(&self) -> GpuProvider {
        GpuProvider::Wgpu
    }

    fn process_delay_and_sum(
        &self,
        config: &BeamformingConfig3D,
        rf_data: &Array4<f32>,
        dynamic_focusing: bool,
        apodization_window: &Beamforming3dApodizationWindow,
        apodization_weights: &Array3<f32>,
        sub_volume_size: Option<(usize, usize, usize)>,
    ) -> KwaversResult<Array3<f32>> {
        if dynamic_focusing {
            let dynamic_focus = DynamicFocusGPU {
                config,
                device: self.device.device().as_ref(),
                queue: self.device.queue().as_ref(),
                pipeline: &self.dynamic_focus_pipeline,
                bind_group_layout: &self.dynamic_focus_bind_group_layout,
            };
            return dynamic_focus.process(rf_data, apodization_window, apodization_weights);
        }

        let delay_sum = DelaySumGPU::new(
            config,
            self.device.device().as_ref(),
            self.device.queue().as_ref(),
            &self.delay_sum_pipeline,
            &self.bind_group_layout,
        );

        match sub_volume_size {
            Some(sub_size) => delay_sum.process_subvolume(
                rf_data,
                dynamic_focusing,
                apodization_window,
                apodization_weights,
                sub_size,
            ),
            None => delay_sum.process(
                rf_data,
                dynamic_focusing,
                apodization_window,
                apodization_weights,
            ),
        }
    }
}

fn beamforming_required_limits() -> DeviceLimits {
    let base = WgpuDevice::default_device_limits();
    DeviceLimits {
        max_buffer_size: base.max_buffer_size,
        max_compute_workgroup_size_x: base.max_compute_workgroup_size_x.max(8),
        max_compute_workgroup_size_y: base.max_compute_workgroup_size_y.max(8),
        max_compute_workgroup_size_z: base.max_compute_workgroup_size_z.max(8),
        max_compute_invocations_per_workgroup: base.max_compute_invocations_per_workgroup.max(512),
        max_compute_workgroup_storage_size: base.max_compute_workgroup_storage_size,
        max_storage_buffers_per_shader_stage: base.max_storage_buffers_per_shader_stage,
        max_buffers_and_acceleration_structures_per_shader_stage: base
            .max_buffers_and_acceleration_structures_per_shader_stage,
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size,
        max_uniform_buffer_binding_size: base.max_uniform_buffer_binding_size,
        max_immediate_size: base.max_immediate_size,
    }
}

fn storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    storage(binding, true)
}

fn storage_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    storage(binding, false)
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::WgpuBeamformingProvider;
    use kwavers_analysis::signal_processing::beamforming::three_dimensional::{
        delay_and_sum_cpu, Beamforming3dApodizationWindow, BeamformingAlgorithm3D,
        BeamformingConfig3D, BeamformingProcessor3D,
    };
    use leto::Array4;

    #[test]
    fn wgpu_das_matches_cpu_reference_when_available() {
        let config = BeamformingConfig3D {
            num_elements_3d: (2, 1, 2),
            element_spacing_3d: (1.0e-3, 1.0e-3, 1.0e-3),
            volume_dims: (4, 1, 4),
            voxel_spacing: (1.0e-3, 1.0e-3, 1.0e-3),
            sound_speed: 1500.0,
            sampling_frequency: 10.0e6,
            ..BeamformingConfig3D::default()
        };

        let mut rf = Array4::<f32>::zeros((1, 4, 64, 1));
        for ch in 0..4 {
            for s in 0..64 {
                rf[[0, ch, s, 0]] = (((ch * 13 + s * 7) % 17) as f32) - 8.0;
            }
        }

        let cpu = delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular)
            .expect("CPU DAS reference must accept the deterministic fixture");

        let Ok(provider) = WgpuBeamformingProvider::new() else {
            return;
        };
        let mut processor = BeamformingProcessor3D::with_provider(config, provider)
            .expect("WGPU provider construction already succeeded");

        let gpu = processor
            .process_volume(
                &rf,
                &BeamformingAlgorithm3D::DelayAndSum {
                    dynamic_focusing: false,
                    apodization: Beamforming3dApodizationWindow::Rectangular,
                    sub_volume_size: None,
                },
            )
            .expect("WGPU DAS reconstruction must dispatch when provider is available");

        assert_eq!(cpu.shape(), gpu.shape(), "CPU/GPU volume dimensions differ");
        for (c, g) in cpu.iter().zip(gpu.iter()) {
            let tol = 1.0e-3f32.mul_add(c.abs(), 1.0e-2);
            assert!(
                (c - g).abs() <= tol,
                "WGPU DAS diverges from CPU reference: cpu={c}, gpu={g}, tol={tol}"
            );
        }
    }

    /// Independent three-frame pulse-echo fixture on the production GPU path.
    /// This test must be explicitly selected on an adapter; absence is not a pass.
    #[test]
    #[ignore = "requires a GPU device"]
    fn wgpu_compounded_reflector_matches_physical_depth_and_cpu() {
        let theta = 20.0_f64.to_radians();
        let phi = -25.0_f64.to_radians();
        let config = BeamformingConfig3D {
            num_elements_3d: (5, 5, 1),
            element_spacing_3d: (1e-3, 1e-3, 1e-3),
            volume_dims: (31, 31, 51),
            voxel_spacing: (1e-3, 1e-3, 1e-3),
            sound_speed: 1500.0,
            sampling_frequency: 10.0e6,
            transmit_steering_angles: vec![(0.0, 0.0), (theta, 0.0), (0.0, phi)],
            ..BeamformingConfig3D::default()
        };
        let reflector = [6e-3_f64, -4e-3, 12e-3];
        let directions = [
            [0.0, 0.0, 1.0],
            [theta.sin(), 0.0, theta.cos()],
            [0.0, phi.sin(), phi.cos()],
        ];
        let mut rf = Array4::<f32>::zeros((3, 25, 256, 1));
        for (frame, direction) in directions.into_iter().enumerate() {
            let tx_distance = reflector
                .iter()
                .zip(direction)
                .map(|(&r, u)| r * u)
                .sum::<f64>();
            for ex in 0..5 {
                for ey in 0..5 {
                    let x = (ex as f64 - 2.0) * 1e-3;
                    let y = (ey as f64 - 2.0) * 1e-3;
                    let rx_distance = (reflector[0] - x)
                        .hypot(reflector[1] - y)
                        .hypot(reflector[2]);
                    let arrival = (tx_distance + rx_distance) * 10.0e6 / 1500.0;
                    for sample in 0..256 {
                        let delta = sample as f64 - arrival;
                        rf[[frame, ex * 5 + ey, sample, 0]] = (-0.5 * delta * delta).exp() as f32;
                    }
                }
            }
        }
        let cpu = delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular)
            .expect("CPU reference");
        let provider = WgpuBeamformingProvider::new().expect("WGPU adapter required");
        let device = provider.device.device().clone();
        let gaussian = Beamforming3dApodizationWindow::Gaussian { sigma: 0.5 };
        let tapered_cpu = delay_and_sum_cpu(&rf, &config, &gaussian).unwrap();
        let mut processor = BeamformingProcessor3D::with_provider(config, provider)
            .expect("production WGPU processor");
        let gpu = processor
            .process_volume(
                &rf,
                &BeamformingAlgorithm3D::DelayAndSum {
                    dynamic_focusing: false,
                    apodization: Beamforming3dApodizationWindow::Rectangular,
                    sub_volume_size: None,
                },
            )
            .expect("production GPU dispatch");
        assert_eq!(gpu.shape(), cpu.shape());
        let mut peak = [0_usize; 3];
        let mut peak_value = f32::NEG_INFINITY;
        for x in 0..31 {
            for y in 0..31 {
                for z in 0..51 {
                    let actual = gpu[[x, y, z]];
                    let reference = cpu[[x, y, z]];
                    assert!(
                        (actual - reference).abs() <= 1e-3 * reference.abs() + 1e-2,
                        "voxel [{x}, {y}, {z}]: GPU {actual}, CPU {reference}"
                    );
                    if actual > peak_value {
                        peak = [x, y, z];
                        peak_value = actual;
                    }
                }
            }
        }
        assert!(
            peak[0].abs_diff(21) <= 1 && peak[1].abs_diff(11) <= 1 && peak[2].abs_diff(37) <= 1,
            "physical reflector peak {peak:?}"
        );
        assert!(gpu[[21, 11, 37]] > 18.0);

        // Repeat the full three-frame reconstruction with a nonuniform aperture.
        // Time host setup through readback, excluding warm-up and validation.
        let algorithm = BeamformingAlgorithm3D::DelayAndSum {
            dynamic_focusing: false,
            apodization: gaussian,
            sub_volume_size: None,
        };
        let allocator = || {
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            device
                .generate_allocator_report()
                .map(|r| (r.total_allocated_bytes, r.total_reserved_bytes))
        };
        drop(processor.process_volume(&rf, &algorithm).unwrap());
        let before = allocator();
        let mut timings = [std::time::Duration::ZERO; 9];
        let mut max_error = 0.0f32;
        let mut tapered_peak = 0;
        for elapsed in &mut timings {
            let start = std::time::Instant::now();
            let tapered = processor.process_volume(&rf, &algorithm).unwrap();
            *elapsed = start.elapsed();
            let mut peak_value = f32::NEG_INFINITY;
            for (index, (&actual, &reference)) in tapered.iter().zip(tapered_cpu.iter()).enumerate()
            {
                if actual > peak_value {
                    peak_value = actual;
                    tapered_peak = index;
                }
                let error = (actual - reference).abs();
                assert!(error <= 1e-3 * reference.abs() + 1e-2);
                max_error = max_error.max(error);
            }
            assert_eq!(tapered_peak, (21 * 31 + 11) * 51 + 37);
        }
        let after = allocator();
        timings.sort_unstable();
        eprintln!("Gaussian compounded DAS voxels={} rectangular_peak={peak:?} gaussian_peak_index={tapered_peak} max_error={max_error} median={:?} device_bytes_allocated_reserved={before:?}->{after:?}", gpu.len(), timings[4]);
        if let (Some((warm, _)), Some((end, _))) = (before, after) {
            assert!(end <= warm, "device allocations grew after warmup");
        }
    }

    /// The positive axial voxel is in range for every delay in both kernels.
    /// Time-constant channel values therefore yield a known weighted sum.
    #[test]
    #[ignore = "requires a WGPU adapter"]
    fn wgpu_apodization_static_and_dynamic() {
        use Beamforming3dApodizationWindow as W;
        let config = BeamformingConfig3D {
            num_elements_3d: (5, 1, 1),
            element_spacing_3d: (0.5e-3, 1e-3, 1e-3),
            volume_dims: (1, 1, 3),
            voxel_spacing: (1e-3, 1e-3, 1e-3),
            sound_speed: 1500.0,
            sampling_frequency: 10.0e6,
            ..BeamformingConfig3D::default()
        };
        let rf = Array4::from_shape_fn((1, 5, 64, 1), |[_, ch, _, _]| (ch + 1) as f32);
        let provider = WgpuBeamformingProvider::new().expect("WGPU adapter is required");
        let info = provider.device.adapter_info().expect("adapter metadata");
        eprintln!("apodization adapter {info:?}");
        if std::env::var_os("KWAVERS_REQUIRE_HARDWARE_GPU").is_some() {
            assert!(
                matches!(
                    info.device_type,
                    wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
                ),
                "expected hardware, got {info:?}"
            );
        }
        let mut processor =
            BeamformingProcessor3D::with_provider(config.clone(), provider).unwrap();
        for (window, expected) in [
            (W::Rectangular, 15.0_f32),
            (W::Hann, 6.0),
            (W::Hamming, 6.72),
            (W::Blackman, 5.04),
            (W::Gaussian { sigma: 0.5 }, 7.451196),
            (W::Gaussian { sigma: 0.0 }, 3.0),
            (W::Custom(vec![0.5, 2.0, 0.0, -1.0]), 5.5),
        ] {
            let cpu = delay_and_sum_cpu(&rf, &config, &window).unwrap();
            for dynamic_focusing in [false, true] {
                let algorithm = BeamformingAlgorithm3D::DelayAndSum {
                    dynamic_focusing,
                    apodization: window.clone(),
                    sub_volume_size: None,
                };
                let start = std::time::Instant::now();
                let gpu = processor
                    .process_volume(&rf, &algorithm)
                    .expect("GPU dispatch and readback");
                let elapsed = start.elapsed();
                let value = gpu[[0, 0, 2]];
                eprintln!("{window:?} dynamic={dynamic_focusing} pressure={value} expected={expected} dispatch_and_readback={elapsed:?}");
                assert!((value - expected).abs() < 2e-5);
                assert!((value - cpu[[0, 0, 2]]).abs() < 2e-5);
            }
        }
    }
}
