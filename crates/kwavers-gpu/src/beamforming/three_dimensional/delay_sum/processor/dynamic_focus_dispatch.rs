//! Dynamic-focus GPU dispatch for [`DynamicFocusGPU`].
//!
//! # Algorithm
//!
//! 1. CPU pre-computes focus delays: for each focus zone *z* and each element
//!    *e*, the delay (in samples) is
//!    ```text
//!    delay[z, e] = (|depth(z)| − |focal_pos(z) − element_pos(e)|) / c · f_s
//!    ```
//!    where the focal point for zone *z* is `(0, 0, min_depth + z·Δz)` and
//!    `Δz = (max_depth − min_depth) / (num_zones − 1)`.
//! 2. CPU uploads the delay table and binds one inactive mask word (variable
//!    aperture is disabled at this tier; the mask buffer must be bound even
//!    though the shader ignores it when `enable_variable_aperture == 0`).
//! 3. GPU runs `dynamic_focus_main` (workgroup 8×8×8), reads the delay table
//!    from the bound storage buffer, and coherently sums delayed RF samples.
//!
//! # References
//! - Synnevåg, Austeng & Holm (2007): Adaptive beamforming applied to medical ultrasound imaging.
//! - Jensen (1996): Field: A Program for Simulating Ultrasound Systems.

#[cfg(feature = "gpu")]
use super::super::params::DynamicFocusParams;
#[cfg(feature = "gpu")]
use kwavers_analysis::signal_processing::beamforming::three_dimensional::{
    Beamforming3dApodizationWindow, BeamformingConfig3D,
};
#[cfg(feature = "gpu")]
use kwavers_core::error::{KwaversError, KwaversResult};
#[cfg(feature = "gpu")]
use leto::{Array3, Array4};
#[cfg(feature = "gpu")]
use wgpu::util::DeviceExt;

/// Default F-number (depth / aperture) for dynamic focusing.
#[cfg(feature = "gpu")]
const DEFAULT_F_NUMBER: f32 = 1.5;
/// Default number of depth-stratified focus zones.
#[cfg(feature = "gpu")]
const DEFAULT_NUM_FOCUS_ZONES: u32 = 32;

/// GPU dynamic-focus delay-and-sum processor.
///
/// Borrows the device, queue, pipeline, and bind group layout that
/// `BeamformingProcessor3D` owns for the dynamic-focus path.
#[cfg(feature = "gpu")]
pub struct DynamicFocusGPU<'a> {
    pub(crate) config: &'a BeamformingConfig3D,
    pub(crate) device: &'a wgpu::Device,
    pub(crate) queue: &'a wgpu::Queue,
    pub(crate) pipeline: &'a wgpu::ComputePipeline,
    pub(crate) bind_group_layout: &'a wgpu::BindGroupLayout,
}

#[cfg(feature = "gpu")]
impl<'a> DynamicFocusGPU<'a> {
    /// Execute dynamic-focus delay-and-sum beamforming on GPU.
    ///
    /// `min_depth` / `max_depth` define the axial range (metres) across which
    /// `num_focus_zones` focal positions are uniformly distributed.  If these
    /// parameters are not supplied via the calling context, sensible defaults
    /// are derived from the volume geometry.
    ///
    /// # Errors
    /// - Propagates `KwaversError::System` on GPU device errors.
    pub fn process(
        &self,
        rf_data: &Array4<f32>,
        _apodization_window: &Beamforming3dApodizationWindow,
        apodization_weights: &Array3<f32>,
    ) -> KwaversResult<Array3<f32>> {
        let rf_dims = rf_data.shape();
        let frames = rf_dims[0];
        let samples = rf_dims[2];

        let (vol_x, vol_y, vol_z) = (
            self.config.volume_dims.0,
            self.config.volume_dims.1,
            self.config.volume_dims.2,
        );

        // Derive focus range in the same centered coordinate frame as `dynamic_focus_3d.wgsl`
        // where `pv.z = (gid.z - (vol_z - 1) * 0.5) * dz`.
        let half_z = (vol_z as f32 - 1.0) * 0.5 * self.config.voxel_spacing.2 as f32;
        let min_depth = -half_z;
        let max_depth = half_z;
        let num_focus_zones = DEFAULT_NUM_FOCUS_ZONES;
        let total_elements = self.config.num_elements_3d.0
            * self.config.num_elements_3d.1
            * self.config.num_elements_3d.2;

        // --- CPU pre-computation of delay table [num_focus_zones × total_elements] ---
        let element_positions = super::element_positions(self.config);
        let mut focus_delays = vec![0.0f32; num_focus_zones as usize * total_elements];
        let c = self.config.sound_speed as f32;
        let fs = self.config.sampling_frequency as f32;
        for zone in 0..num_focus_zones as usize {
            let depth = if num_focus_zones > 1 {
                min_depth + zone as f32 * (max_depth - min_depth) / (num_focus_zones - 1) as f32
            } else {
                (min_depth + max_depth) * 0.5
            };
            let focus = [0.0f32, 0.0, depth];
            for (elem_idx, ep) in element_positions.iter().enumerate() {
                let dx = focus[0] - ep[0];
                let dy = focus[1] - ep[1];
                let dz = focus[2] - ep[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                // Transmit focusing delay relative to array center so all channels
                // arrive simultaneously at `focus = [0, 0, depth]`:
                //   t_tx(ch) + t_rx(ch) = |depth|/c + (|pv - ep| - |focus - ep|)/c
                focus_delays[zone * total_elements + elem_idx] = (depth.abs() - dist) / c * fs;
            }
        }

        // --- GPU buffer uploads ---
        let rf_flat = rf_data.as_slice().ok_or_else(|| {
            KwaversError::InvalidInput("3D DAS requires contiguous rf_data".into())
        })?;
        let rf_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("DF RF Data"),
                contents: eunomia::layout::cast_slice(rf_flat),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        let output_buffer = super::output_buffer(self.device, self.config)?;

        let apodization_flat = apodization_weights.as_slice().ok_or_else(|| {
            KwaversError::InvalidInput("3D DAS requires contiguous apodization_weights".into())
        })?;
        let apodization_buffer =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("DF Apodization"),
                    contents: eunomia::layout::cast_slice(apodization_flat),
                    usage: wgpu::BufferUsages::STORAGE,
                });

        let element_positions_buffer =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("DF Element Positions"),
                    contents: eunomia::layout::cast_slice(&element_positions),
                    usage: wgpu::BufferUsages::STORAGE,
                });

        let focus_delays_buffer =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("DF Focus Delays"),
                    contents: eunomia::layout::cast_slice(&focus_delays),
                    usage: wgpu::BufferUsages::STORAGE,
                });

        let aperture_masks_buffer =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("DF Aperture Masks"),
                    // The shader never reads this binding with variable aperture disabled.
                    contents: eunomia::layout::bytes_of(&0u32),
                    usage: wgpu::BufferUsages::STORAGE,
                });

        let params = DynamicFocusParams {
            volume_dims: [vol_x as u32, vol_y as u32, vol_z as u32],
            _padding1: 0,
            voxel_spacing: [
                self.config.voxel_spacing.0 as f32,
                self.config.voxel_spacing.1 as f32,
                self.config.voxel_spacing.2 as f32,
            ],
            _padding2: 0,
            num_elements: [
                self.config.num_elements_3d.0 as u32,
                self.config.num_elements_3d.1 as u32,
                self.config.num_elements_3d.2 as u32,
            ],
            _padding3: 0,
            element_spacing: [
                self.config.element_spacing_3d.0 as f32,
                self.config.element_spacing_3d.1 as f32,
                self.config.element_spacing_3d.2 as f32,
            ],
            _padding4: 0,
            sound_speed: c,
            sampling_freq: fs,
            center_freq: self.config.center_frequency as f32,
            f_number: DEFAULT_F_NUMBER,
            min_depth,
            max_depth,
            num_focus_zones,
            _padding5: 0,
            num_frames: frames as u32,
            num_samples: samples as u32,
            enable_variable_aperture: 0,
            _padding6: 0,
        };

        let params_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("DF Params"),
                contents: eunomia::layout::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dynamic Focus Bind Group"),
            layout: self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: rf_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: apodization_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: element_positions_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: focus_delays_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: aperture_masks_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Dynamic Focus Encoder"),
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Dynamic Focus Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            // Must match @workgroup_size in dynamic_focus_3d.wgsl (8³ = 512).
            let ws = 8_usize;
            pass.dispatch_workgroups(
                vol_x.div_ceil(ws) as u32,
                vol_y.div_ceil(ws) as u32,
                vol_z.div_ceil(ws) as u32,
            );
        }

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DF Staging"),
            size: output_buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        #[cfg(test)]
        {
            // Logical WGPU buffer sizes are also available on Metal, where
            // the backend allocator may not expose a heap report.
            let bytes = rf_buffer.size()
                + apodization_buffer.size()
                + element_positions_buffer.size()
                + output_buffer.size()
                + params_buffer.size()
                + focus_delays_buffer.size()
                + aperture_masks_buffer.size()
                + staging.size();
            let channels = rf_dims[1] as u64;
            let common =
                (rf_data.len() as u64 * 4) + 16 * channels + 8 * (vol_x * vol_y * vol_z) as u64;
            assert_eq!(
                bytes,
                common + 112 + 4 + 4 * channels * u64::from(num_focus_zones)
            );
            eprintln!("dynamic DAS logical_buffer_bytes={bytes}");
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging, 0, staging.size());
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        receiver
            .recv()
            .map_err(|error| {
                KwaversError::GpuError(format!("dynamic-focus map callback: {error}"))
            })?
            .map_err(|error| crate::gpu::map_buffer_async_error("dynamic-focus readback", error))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|error| crate::gpu::map_buffer_range_error("dynamic-focus readback", error))?;
        let result_f32: &[f32] = eunomia::layout::cast_slice(&mapped);
        let result = Array3::from_shape_fn([vol_x, vol_y, vol_z], |[x, y, z]| {
            result_f32[x + y * vol_x + z * vol_x * vol_y]
        });
        drop(mapped);
        staging.unmap();

        Ok(result)
    }
}
