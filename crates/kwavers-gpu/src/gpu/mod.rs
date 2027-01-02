//! GPU acceleration module for acoustic simulations
//!
//! This module provides GPU-accelerated implementations of core algorithms
//! through provider-generic Hephaestus device seams. The current production
//! kernels use WGSL over WGPU; CUDA and future providers enter through the
//! provider traits before they implement real kernel dispatch.
//! ## Not yet implemented
//!
//! - **Bubble dynamics kernels**: CUDA/OpenCL/WGSL compute shaders for Keller-Miksis
//!   equation integration on-device.
//! - **GPU-accelerated PINN training**: Automatic differentiation for physics-informed
//!   networks without CPU round-trips.
//! - **Unified multi-GPU memory**: Shared memory management for large-scale cavitation
//!   simulations across multiple devices.
//! - **Memory coalescing**: Layout optimizations for 3D grid accesses on GPU.

pub mod backend;
pub mod buffer;
pub mod buffers;
pub mod compute_kernels;
pub mod device;
pub mod memory;
pub mod multi_gpu;
pub mod pipeline;
pub mod shaders;
pub mod thermal_acoustic;

pub use backend::GpuBackend;
// Single canonical GpuBufferData — `gpu/buffer.rs` is the SSOT.
// `gpu/buffers.rs` exposes only GpuBufferManager (the named-pool layer).
pub use buffer::{BufferUsage, GpuBufferData};
pub use buffers::GpuBufferManager;
pub use compute_kernels::{AcousticFieldKernel, WaveEquationGpu};
pub use device::{GpuDevice, GpuDeviceInfo, GpuDeviceProvider};
pub use memory::{GpuMemoryPoolType, UnifiedMemoryManager};
pub use multi_gpu::{GpuAffinity, MultiGpuContext};
pub use shaders::neural_network::NeuralNetworkShader;
pub use thermal_acoustic::{
    GpuThermalAcousticBuffers, GpuThermalAcousticConfig, GpuThermalAcousticSolver,
    ThermalAcousticBufferProvider, ThermalAcousticSolverProvider, WgpuThermalAcousticBuffers,
    WgpuThermalAcousticSolverProvider,
};

use crate::backend::provider::map_hephaestus_error;
use hephaestus_core::{DeviceFeature, DeviceLimits, DevicePreference};
use hephaestus_wgpu::WgpuDevice;
use kwavers_core::error::{KwaversError, KwaversResult};

pub(crate) fn map_buffer_async_error(
    context: &'static str,
    err: wgpu::BufferAsyncError,
) -> KwaversError {
    KwaversError::GpuError(format!("{context}: {err}"))
}

pub(crate) fn map_buffer_range_error(
    context: &'static str,
    err: wgpu::MapRangeError,
) -> KwaversError {
    KwaversError::GpuError(format!("{context}: {err}"))
}

/// RAII guard that runs an unmap callback when a mapped GPU buffer leaves scope.
///
/// Bind to a named variable immediately after `map_async` succeeds (and before
/// `get_mapped_range`) so the buffer is unmapped on normal completion, early
/// `?`, and unwinding.
#[must_use = "bind to a named variable so the buffer stays mapped for the scope"]
pub(crate) struct MappedBufferGuard<F: FnOnce()> {
    on_drop: Option<F>,
}

impl<F: FnOnce()> MappedBufferGuard<F> {
    pub(crate) fn new(on_drop: F) -> Self {
        Self {
            on_drop: Some(on_drop),
        }
    }
}

impl<F: FnOnce()> Drop for MappedBufferGuard<F> {
    fn drop(&mut self) {
        if let Some(on_drop) = self.on_drop.take() {
            on_drop();
        }
    }
}

/// Construct an RAII drop guard that unmaps `buffer` when dropped.
#[must_use = "bind to a named variable so the buffer stays mapped for the scope"]
pub(crate) fn mapped_buffer_guard(buffer: &wgpu::Buffer) -> MappedBufferGuard<impl FnOnce() + '_> {
    MappedBufferGuard::new(move || buffer.unmap())
}

/// GPU device capabilities
#[derive(Debug, Clone)]
pub struct CoreGpuCapabilities {
    /// Maximum buffer size in bytes
    pub max_buffer_size: u64,
    /// Maximum workgroup size
    pub max_workgroup_size: [u32; 3],
    /// Maximum compute invocations per workgroup
    pub max_compute_invocations: u32,
    /// Supports 64-bit floats
    pub supports_f64: bool,
    /// Supports atomic operations
    pub supports_atomics: bool,
}

/// Main GPU context for acoustic simulations
#[derive(Debug)]
pub struct CoreGpuContext<P = WgpuDevice>
where
    P: GpuDeviceProvider,
{
    device: GpuDevice<P>,
    capabilities: CoreGpuCapabilities,
}

impl<P> CoreGpuContext<P>
where
    P: GpuDeviceProvider,
{
    /// Acquire a provider-backed GPU context with explicit requirements.
    ///
    /// # Errors
    ///
    /// `SystemError::GpuNotAvailable` when this host has no compatible
    /// accelerator adapter; `KwaversError::GpuError` when a present adapter
    /// cannot satisfy the requested preference, optional features, or limits.
    pub fn acquire_with_requirements(
        label: &str,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> KwaversResult<Self> {
        let provider =
            P::try_acquire_device(label, device_preference, optional_features, required_limits)
                .map_err(|error| map_hephaestus_error("GPU device", error))?;

        Ok(Self::from_provider(provider))
    }

    /// Build a context from an already-acquired Hephaestus provider.
    #[must_use]
    pub fn from_provider(provider: P) -> Self {
        let device = GpuDevice::from_provider(provider);
        let info = device.info();
        log::info!("GPU: {} ({})", info.name, info.backend);

        let limits = device.limits();
        let capabilities = CoreGpuCapabilities {
            max_buffer_size: limits.max_buffer_size,
            max_workgroup_size: [
                limits.max_compute_workgroup_size_x,
                limits.max_compute_workgroup_size_y,
                limits.max_compute_workgroup_size_z,
            ],
            max_compute_invocations: limits.max_compute_invocations_per_workgroup,
            supports_f64: device.supports_feature(DeviceFeature::ShaderF64),
            supports_atomics: P::supports_core_atomics(),
        };

        Self {
            device,
            capabilities,
        }
    }

    /// Borrow the concrete provider device.
    #[must_use]
    pub fn provider(&self) -> &P {
        self.device.provider()
    }

    /// Get capabilities
    pub fn capabilities(&self) -> &CoreGpuCapabilities {
        &self.capabilities
    }
}

impl CoreGpuContext<WgpuDevice> {
    /// Create a new WGPU context for the current WGSL kernels.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn new() -> KwaversResult<Self> {
        Self::try_new()
    }

    /// Create a new WGPU context synchronously for the current WGSL kernels.
    ///
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    pub fn try_new() -> KwaversResult<Self> {
        Self::acquire_with_requirements(
            "Kwavers GPU Device",
            DevicePreference::HighPerformance,
            &[
                DeviceFeature::MappablePrimaryBuffers,
                DeviceFeature::ImmediateData,
            ],
            Self::required_limits(),
        )
    }

    pub(crate) fn required_limits() -> DeviceLimits {
        let baseline = device::minimal_compute_limits();
        DeviceLimits {
            max_buffer_size: baseline.max_buffer_size,
            max_storage_buffers_per_shader_stage: baseline.max_storage_buffers_per_shader_stage,
            max_buffers_and_acceleration_structures_per_shader_stage: baseline
                .max_buffers_and_acceleration_structures_per_shader_stage,
            max_storage_buffer_binding_size: baseline.max_storage_buffer_binding_size,
            max_uniform_buffer_binding_size: baseline.max_uniform_buffer_binding_size,
            max_compute_workgroup_storage_size: 16384,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_size_x: 256,
            max_compute_workgroup_size_y: 256,
            max_compute_workgroup_size_z: 64,
            max_immediate_size: 128,
        }
    }

    /// Get device reference
    pub fn device(&self) -> &wgpu::Device {
        self.device.wgpu_device()
    }

    /// Get queue reference
    pub fn queue(&self) -> &wgpu::Queue {
        self.device.wgpu_queue()
    }

    /// Submit command buffer
    pub fn submit(&self, commands: wgpu::CommandBuffer) {
        self.queue().submit(std::iter::once(commands));
    }
}
