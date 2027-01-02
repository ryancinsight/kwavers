//! GPU delay-and-sum beamforming processor.

mod dispatch;
pub(crate) mod dynamic_focus_dispatch;

#[cfg(feature = "gpu")]
use kwavers_analysis::signal_processing::beamforming::three_dimensional::BeamformingConfig3D;

/// GPU delay-and-sum beamforming implementation.
///
/// Only available when the `gpu` feature is enabled. Construction is owned by
/// [`crate::beamforming::three_dimensional::WgpuBeamformingProvider`].
#[cfg(feature = "gpu")]
pub struct DelaySumGPU<'a> {
    pub(super) config: &'a BeamformingConfig3D,
    pub(super) device: &'a wgpu::Device,
    pub(super) queue: &'a wgpu::Queue,
    pub(super) pipeline: &'a wgpu::ComputePipeline,
    pub(super) bind_group_layout: &'a wgpu::BindGroupLayout,
}

#[cfg(feature = "gpu")]
impl<'a> DelaySumGPU<'a> {
    /// Create new GPU delay-and-sum processor.
    pub fn new(
        config: &'a BeamformingConfig3D,
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        pipeline: &'a wgpu::ComputePipeline,
        bind_group_layout: &'a wgpu::BindGroupLayout,
    ) -> Self {
        Self {
            config,
            device,
            queue,
            pipeline,
            bind_group_layout,
        }
    }
}

/// Both kernels overwrite each in-bounds voxel. Avoid uploading a host volume
/// of zeros and use the same byte count for the readback buffer.
#[cfg(feature = "gpu")]
fn output_buffer(
    device: &wgpu::Device,
    config: &BeamformingConfig3D,
) -> kwavers_core::error::KwaversResult<wgpu::Buffer> {
    let (x, y, z) = config.volume_dims;
    let size = [x, y, z]
        .into_iter()
        .try_fold(size_of::<f32>(), usize::checked_mul)
        .filter(|&bytes| {
            bytes > 0 && bytes as u64 <= device.limits().max_storage_buffer_binding_size
        })
        .ok_or_else(|| {
            kwavers_core::error::KwaversError::InvalidInput(
                "invalid 3D DAS output buffer size".into(),
            )
        })?;
    Ok(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("3D DAS output"),
        size: size as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }))
}

/// Match C-order RF channels and weights. Each triple is tightly packed for WGSL.
#[cfg(feature = "gpu")]
fn element_positions(config: &BeamformingConfig3D) -> Vec<[f32; 3]> {
    let (nx, ny, nz) = config.num_elements_3d;
    let (dx, dy, dz) = config.element_spacing_3d;
    let mut positions = Vec::with_capacity(nx * ny * nz);
    for ex in 0..nx {
        let x = ((nx - 1) as f32).mul_add(-0.5, ex as f32) * dx as f32;
        for ey in 0..ny {
            let y = ((ny - 1) as f32).mul_add(-0.5, ey as f32) * dy as f32;
            for ez in 0..nz {
                let z = ((nz - 1) as f32).mul_add(-0.5, ez as f32) * dz as f32;
                positions.push([x, y, z]);
            }
        }
    }
    positions
}
