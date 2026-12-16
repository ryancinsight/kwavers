//! Provider-generic thermal-acoustic solver wrapper and WGPU implementation.
//!
//! SRP: changes when the pipeline layout, workgroup dispatch, or time-step
//! protocol changes.

use super::buffers::{ThermalAcousticBufferProvider, WgpuThermalAcousticBuffers};
use super::config::GpuThermalAcousticConfig;
use super::shader::thermal_acoustic_wgsl;
use crate::backend::{
    init::GpuProviderContext,
    provider::{GpuKernelProvider, GpuProviderBackend},
};
use hephaestus_wgpu::WgpuDevice;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_solver::backend::traits::BackendCapabilities;

/// Provider contract for thermal-acoustic solver execution.
pub trait ThermalAcousticSolverProvider: GpuKernelProvider<Scalar = f32> {
    /// Buffer provider used by this solver provider.
    type Buffers: ThermalAcousticBufferProvider<Scalar = f32>;

    /// Execute one time step of the coupled thermal-acoustic simulation.
    ///
    /// # Errors
    ///
    /// Returns a GPU error when command encoding or submission fails.
    fn step(&self) -> KwaversResult<()>;

    /// Return the thermal-acoustic configuration.
    fn config(&self) -> GpuThermalAcousticConfig;

    /// Borrow the provider-owned buffers.
    fn buffers(&self) -> &Self::Buffers;
}

/// Provider-generic GPU-accelerated thermal-acoustic coupling solver.
#[derive(Debug)]
pub struct GpuThermalAcousticSolver<P = WgpuThermalAcousticSolverProvider>
where
    P: ThermalAcousticSolverProvider,
{
    provider: P,
}

impl GpuThermalAcousticSolver<WgpuThermalAcousticSolverProvider> {
    /// Create a WGPU-backed thermal-acoustic solver.
    /// # Errors
    /// - Propagates errors returned by called functions.
    pub fn new(config: super::ThermalAcousticInput) -> KwaversResult<Self> {
        WgpuThermalAcousticSolverProvider::new(config).map(Self::from_provider)
    }
}

impl<P> GpuThermalAcousticSolver<P>
where
    P: ThermalAcousticSolverProvider,
{
    /// Build a solver wrapper from a concrete provider implementation.
    #[must_use]
    pub const fn from_provider(provider: P) -> Self {
        Self { provider }
    }

    /// Borrow the concrete solver provider.
    #[must_use]
    pub const fn provider(&self) -> &P {
        &self.provider
    }

    /// Execute one time step of the coupled thermal-acoustic simulation.
    ///
    /// # Errors
    /// - Propagates errors returned by called functions.
    pub fn step(&self) -> KwaversResult<()> {
        self.provider.step()
    }

    /// Return the thermal-acoustic configuration.
    #[must_use]
    pub fn config(&self) -> GpuThermalAcousticConfig {
        self.provider.config()
    }

    /// Borrow the provider-owned buffers.
    #[must_use]
    pub fn buffers(&self) -> &P::Buffers {
        self.provider.buffers()
    }
}

/// Each pipeline declares only the buffers its entry point actually uses.
/// The velocity update is split in two to stay within the baseline total
/// buffer limit (8), including the uniform.
pub(super) const PASS_BINDINGS: [(&str, &[u32]); 4] = [
    ("update_pressure", &[0, 1, 3, 5, 7, 9, 10, 11]),
    ("update_velocity_xy", &[0, 2, 3, 4, 5, 9, 11]),
    ("update_velocity_z", &[0, 6, 7, 9, 11]),
    ("update_thermal", &[8, 9, 10, 11]),
];

// Physical dispatch axes z/y/x; mirrors the WGSL tile and retains a
// logical tile of (8, 8, 4), including the original per-axis dispatch bounds.
const DISPATCH_TILE: [u32; 3] = [4, 8, 8];

pub(super) fn dispatch_groups([nx, ny, nz]: [u32; 3]) -> [u32; 3] {
    [
        nz.div_ceil(DISPATCH_TILE[0]),
        ny.div_ceil(DISPATCH_TILE[1]),
        nx.div_ceil(DISPATCH_TILE[2]),
    ]
}

#[derive(Debug)]
struct ThermalPass {
    entry: &'static str,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

/// WGPU implementation of the thermal-acoustic solver provider.
/// Separate compute passes retain the pressure/velocity/thermal dependencies.
#[derive(Debug)]
pub struct WgpuThermalAcousticSolverProvider {
    pub(super) context: GpuProviderContext<WgpuDevice>,
    pub(super) config: GpuThermalAcousticConfig,
    pub(super) buffers: WgpuThermalAcousticBuffers,
    passes: [ThermalPass; 4],
}

impl WgpuThermalAcousticSolverProvider {
    /// Create a WGPU thermal-acoustic solver provider.
    /// # Errors
    /// - Propagates errors returned by called functions.
    pub fn new(config: super::ThermalAcousticInput) -> KwaversResult<Self> {
        let config = config.pack()?;
        let context = GpuProviderContext::<WgpuDevice>::new()?;
        let device = context.device();
        let queue = context.queue();
        let buffers = WgpuThermalAcousticBuffers::new(device, queue, &config)?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Thermal-Acoustic Fused Kernel"),
            source: wgpu::ShaderSource::Wgsl(thermal_acoustic_wgsl().into()),
        });

        let limits = device.limits();
        for (entry, bindings) in PASS_BINDINGS {
            let storage = bindings.iter().filter(|&&binding| binding != 11).count() as u32;
            if storage > limits.max_storage_buffers_per_shader_stage
                || bindings.len() as u32
                    > limits.max_buffers_and_acceleration_structures_per_shader_stage
            {
                return Err(KwaversError::GpuError(format!(
                    "Thermal-acoustic pass {entry} needs {storage} storage and {} total buffers",
                    bindings.len()
                )));
            }
        }
        let passes = PASS_BINDINGS.map(|(entry, bindings)| {
            let bgl = build_bgl(device, bindings);
            let bind_group = build_bind_group(device, &bgl, &buffers, bindings);
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            ThermalPass {
                entry,
                pipeline,
                bind_group,
            }
        });

        Ok(Self {
            context,
            config,
            buffers,
            passes,
        })
    }
}

impl GpuProviderBackend for WgpuThermalAcousticSolverProvider {
    type Device = WgpuDevice;

    fn hephaestus_device(&self) -> &Self::Device {
        self.context.hephaestus_device()
    }

    fn device_name(&self) -> &str {
        self.context.device_name()
    }

    fn synchronize(&self) -> KwaversResult<()> {
        self.context.synchronize()
    }
}

impl GpuKernelProvider for WgpuThermalAcousticSolverProvider {
    type Scalar = f32;

    fn capabilities(&self) -> BackendCapabilities {
        let limits = self.context.hephaestus_device().device_limits();
        BackendCapabilities {
            supports_fft: false,
            supports_f64: false,
            supports_f32: true,
            supports_async: true,
            max_parallelism: limits.max_compute_invocations_per_workgroup as usize,
            supports_unified_memory: false,
        }
    }

    fn is_available(&self) -> bool {
        true
    }

    fn available_memory(&self) -> usize {
        match usize::try_from(
            self.context
                .hephaestus_device()
                .device_limits()
                .max_buffer_size,
        ) {
            Ok(bytes) => bytes,
            Err(_) => usize::MAX,
        }
    }

    fn estimate_peak_performance(&self) -> f64 {
        0.0
    }
}

impl ThermalAcousticSolverProvider for WgpuThermalAcousticSolverProvider {
    type Buffers = WgpuThermalAcousticBuffers;

    fn step(&self) -> KwaversResult<()> {
        let device = self.context.device();
        let queue = self.context.queue();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Thermal-Acoustic Step Encoder"),
        });

        // WGSL maps dispatch (x, y, z) to logical (z, y, x), keeping
        // adjacent dispatch lanes on contiguous Leto coordinates.
        let groups = dispatch_groups([self.config.nx, self.config.ny, self.config.nz]);

        // Snapshot the uploaded/current state exactly once before stepping.
        // All kernels then read the previous state or committed pressure.
        let buf = &self.buffers;
        let size = buf.grid_size * core::mem::size_of::<f32>() as u64;
        for (current, previous) in [
            (&buf.pressure_curr, &buf.pressure_prev),
            (&buf.velocity_x_curr, &buf.velocity_x_prev),
            (&buf.velocity_y_curr, &buf.velocity_y_prev),
            (&buf.velocity_z_curr, &buf.velocity_z_prev),
            (&buf.temperature_curr, &buf.temperature_prev),
        ] {
            encoder.copy_buffer_to_buffer(current, 0, previous, 0, size);
        }

        for kernel in &self.passes {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(kernel.entry),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &kernel.bind_group, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        }

        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    fn config(&self) -> GpuThermalAcousticConfig {
        self.config
    }

    fn buffers(&self) -> &Self::Buffers {
        &self.buffers
    }
}

fn build_bgl(device: &wgpu::Device, bindings: &[u32]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = bindings
        .iter()
        .map(|&binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match binding {
                    11 => wgpu::BufferBindingType::Uniform,
                    1 | 3 | 5 | 7 | 9 => wgpu::BufferBindingType::Storage { read_only: true },
                    _ => wgpu::BufferBindingType::Storage { read_only: false },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Thermal-Acoustic Pass Layout"),
        entries: &entries,
    })
}

fn build_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &WgpuThermalAcousticBuffers,
    bindings: &[u32],
) -> wgpu::BindGroup {
    let fields = [
        &buf.pressure_curr,
        &buf.pressure_prev,
        &buf.velocity_x_curr,
        &buf.velocity_x_prev,
        &buf.velocity_y_curr,
        &buf.velocity_y_prev,
        &buf.velocity_z_curr,
        &buf.velocity_z_prev,
        &buf.temperature_curr,
        &buf.temperature_prev,
        &buf.q_ac,
        &buf.config_buffer,
    ];
    let entries: Vec<_> = bindings
        .iter()
        .map(|&binding| wgpu::BindGroupEntry {
            binding,
            resource: fields[binding as usize].as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Thermal-Acoustic Pass Bind Group"),
        layout,
        entries: &entries,
    })
}
