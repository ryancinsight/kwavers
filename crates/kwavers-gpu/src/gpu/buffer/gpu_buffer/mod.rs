//! `GpuBufferData`: GPU buffer allocation, write, and accessor methods.

mod readback;
#[cfg(test)]
mod tests;

use once_cell::sync::OnceCell;
use wgpu::util::DeviceExt;

use crate::gpu::{CoreGpuContext, GpuDevice};
use kwavers_core::error::KwaversResult;

/// GPU buffer wrapper providing safe, high-level buffer operations
///
/// `GpuBufferData` manages GPU memory allocation and provides type-safe operations
/// for transferring data between CPU and GPU. It handles the complexity of
/// staging buffers and async operations required for GPU-to-CPU data transfer.
///
/// This is the canonical GPU buffer type for the kwavers codebase.
/// [`GpuBufferManager`](crate::gpu::GpuBufferManager) uses this type for named-buffer pools.
///
/// # Buffer Usage Patterns
///
/// - **Storage Buffer**: Use `BufferUsage::STORAGE` for compute shader read/write
/// - **Uniform Buffer**: Use `BufferUsage::UNIFORM` for shader constants
/// - **GPU-to-CPU**: Uses direct `MAP_READ` when available, otherwise `COPY_SRC`
///   on the main buffer with a cached staging buffer
/// - **CPU-to-GPU**: Requires `COPY_DST` on main buffer
///
/// # Examples
///
/// ```no_run
/// # use kwavers_gpu::gpu::buffer::{BufferUsage, GpuBufferData};
/// # async fn example(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), Box<dyn std::error::Error>> {
/// // Create empty buffer for compute output
/// let buffer = GpuBufferData::create(
///     device,
///     1024,  // size in bytes
///     BufferUsage::STORAGE | BufferUsage::COPY_SRC
/// )?;
///
/// // Write data to buffer
/// let data = vec![1.0f32; 256];
/// buffer.write(queue, &data);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct GpuBufferData {
    pub(super) buffer: wgpu::Buffer,
    pub(super) size: usize,
    /// Usage flags queried by `read_to_vec` to select MAP_READ vs COPY_SRC readback path.
    pub(super) usage: wgpu::BufferUsages,
    /// Serializes concurrent `read_to_vec` calls so they do not race on
    /// `self.buffer` (direct `MAP_READ`) or `readback_staging` (`COPY_SRC`).
    readback_lock: readback::ReadbackLock,
    /// Lazily initialized readback staging buffer reused across `read_to_vec`
    /// calls. This avoids reallocating a fresh staging buffer for every read.
    pub(super) readback_staging: OnceCell<wgpu::Buffer>,
}

impl GpuBufferData {
    /// Create an empty, labeled GPU buffer (infallible).
    ///
    /// Primary constructor used by [`GpuBufferManager`](crate::gpu::GpuBufferManager) and
    /// any call site that requires a diagnostic label. `wgpu::Device::create_buffer`
    /// panics on OOM rather than returning an error, so this constructor is infallible.
    ///
    /// # Arguments
    ///
    /// * `device` - GPU device for buffer allocation
    /// * `label`  - Debug label attached to the wgpu buffer
    /// * `size`   - Size of buffer in bytes
    /// * `usage`  - Buffer usage flags (combine with `|`)
    pub fn new(device: &wgpu::Device, label: &str, size: usize, usage: wgpu::BufferUsages) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size as u64,
            usage,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            size,
            usage,
            readback_lock: readback::ReadbackLock::default(),
            readback_staging: OnceCell::new(),
        }
    }

    /// Create a labeled GPU buffer initialized with `data` (infallible).
    ///
    /// Copies `data` to device memory at construction time.
    /// The data type must implement `eunomia::Pod` for safe byte-level copying.
    ///
    /// # Type Parameters
    ///
    /// * `T` - Element type implementing `eunomia::Pod`
    ///
    /// # Arguments
    ///
    /// * `device` - GPU device for buffer allocation
    /// * `label`  - Debug label attached to the wgpu buffer
    /// * `data`   - Slice of data to copy to GPU
    /// * `usage`  - Buffer usage flags
    pub fn new_with_data<T: eunomia::Pod>(
        device: &wgpu::Device,
        label: &str,
        data: &[T],
        usage: wgpu::BufferUsages,
    ) -> Self {
        let bytes = eunomia::layout::cast_slice(data);
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage,
        });
        Self {
            buffer,
            size: bytes.len(),
            usage,
            readback_lock: readback::ReadbackLock::default(),
            readback_staging: OnceCell::new(),
        }
    }

    /// Create an empty GPU buffer (unlabeled convenience form).
    ///
    /// Allocates GPU memory of the specified size with given usage flags.
    /// The buffer contents are uninitialized. Prefer [`GpuBufferData::new`] when
    /// a diagnostic label is available.
    ///
    /// # Arguments
    ///
    /// * `device` - GPU device for buffer allocation
    /// * `size` - Size of buffer in bytes
    /// * `usage` - Buffer usage flags (can combine multiple flags with `|`)
    ///
    /// # Returns
    ///
    /// Returns `Ok(GpuBufferData)` on success, or an error if allocation fails.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn create(
        device: &wgpu::Device,
        size: usize,
        usage: wgpu::BufferUsages,
    ) -> KwaversResult<Self> {
        Ok(Self::new(device, "kwavers_buffer", size, usage))
    }

    /// Create an empty GPU buffer through a provider-owned context.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    pub fn create_in_context(
        context: &CoreGpuContext,
        size: usize,
        usage: wgpu::BufferUsages,
    ) -> KwaversResult<Self> {
        Self::create(context.device(), size, usage)
    }

    /// Create an empty GPU buffer through a provider-owned device.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    pub fn create_on_device(
        device: &GpuDevice,
        size: usize,
        usage: wgpu::BufferUsages,
    ) -> KwaversResult<Self> {
        Self::create(device.wgpu_device(), size, usage)
    }

    /// Create a GPU buffer initialized with data (unlabeled convenience form).
    ///
    /// Allocates GPU memory and immediately copies the provided data.
    /// The data type must implement `eunomia::Pod` for safe byte-level copying.
    /// Prefer [`GpuBufferData::new_with_data`] when a diagnostic label is available.
    ///
    /// # Type Parameters
    ///
    /// * `T` - Data type implementing `eunomia::Pod` (e.g., f32, u32, [f32; 4])
    ///
    /// # Arguments
    ///
    /// * `device` - GPU device for buffer allocation
    /// * `data` - Slice of data to copy to GPU
    /// * `usage` - Buffer usage flags
    ///
    /// # Returns
    ///
    /// Returns `Ok(GpuBufferData)` with data copied, or an error if allocation fails.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn create_with_data<T: eunomia::Pod>(
        device: &wgpu::Device,
        data: &[T],
        usage: wgpu::BufferUsages,
    ) -> KwaversResult<Self> {
        Ok(Self::new_with_data(device, "kwavers_buffer", data, usage))
    }

    /// Create a GPU buffer initialized with data through a provider-owned
    /// context.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    pub fn create_with_data_in_context<T: eunomia::Pod>(
        context: &CoreGpuContext,
        data: &[T],
        usage: wgpu::BufferUsages,
    ) -> KwaversResult<Self> {
        Self::create_with_data(context.device(), data, usage)
    }

    /// Create a GPU buffer initialized with data through a provider-owned
    /// device.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    pub fn create_with_data_on_device<T: eunomia::Pod>(
        device: &GpuDevice,
        data: &[T],
        usage: wgpu::BufferUsages,
    ) -> KwaversResult<Self> {
        Self::create_with_data(device.wgpu_device(), data, usage)
    }

    /// Write data to GPU buffer.
    ///
    /// Synchronously writes data from CPU to GPU using the queue.
    /// The buffer must have `COPY_DST` usage flag.
    ///
    /// # Type Parameters
    ///
    /// * `T` - Data type implementing `eunomia::Pod`
    ///
    /// # Arguments
    ///
    /// * `queue` - GPU queue for write operation
    /// * `data` - Slice of data to write
    ///
    /// # Panics
    ///
    /// Panics if data size exceeds buffer size.
    pub fn write<T: eunomia::Pod>(&self, queue: &wgpu::Queue, data: &[T]) {
        let bytes = eunomia::layout::cast_slice(data);
        queue.write_buffer(&self.buffer, 0, bytes);
    }

    /// Write data through a provider-owned context.
    pub fn write_in_context<T: eunomia::Pod>(&self, context: &CoreGpuContext, data: &[T]) {
        self.write(context.queue(), data);
    }

    /// Write data through a provider-owned device.
    pub fn write_on_device<T: eunomia::Pod>(&self, device: &GpuDevice, data: &[T]) {
        self.write(device.wgpu_queue(), data);
    }

    /// Get reference to underlying wgpu buffer.
    ///
    /// Provides access to the raw `wgpu::Buffer` for advanced operations.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Get buffer size in bytes.
    pub fn size(&self) -> usize {
        self.size
    }
}
