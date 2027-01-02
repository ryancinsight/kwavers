//! `GpuBufferData::read_to_vec`: async GPU-to-CPU readback with lazy staging buffer.

use std::collections::VecDeque;
use std::sync::Mutex;

use kwavers_core::error::{KwaversError, KwaversResult};

use crate::gpu::{CoreGpuContext, GpuDevice};

use super::GpuBufferData;

/// Cancellation-safe async mutex for serializing GPU buffer readbacks without
/// holding a `std::sync::MutexGuard` across `.await`.
#[derive(Debug, Default)]
pub(super) struct ReadbackLock {
    state: Mutex<ReadbackLockState>,
}

#[derive(Debug, Default)]
struct ReadbackLockState {
    locked: bool,
    next_id: u64,
    waiters: VecDeque<(u64, flume::Sender<()>)>,
}

impl ReadbackLock {
    pub(super) async fn acquire(&self) -> ReadbackPermit<'_> {
        let (id, rx) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.locked {
                state.locked = true;
                return ReadbackPermit { lock: self };
            }
            let id = state.next_id;
            state.next_id = state.next_id.wrapping_add(1);
            let (tx, rx) = flume::bounded(1);
            state.waiters.push_back((id, tx));
            (id, rx)
        };

        // Drop order: `guard` drops before `rx`, so if this future is cancelled
        // after a token was sent, `WaiterGuard::drop` still passes ownership on.
        let mut guard = WaiterGuard {
            lock: self,
            id,
            completed: false,
        };
        let _ = rx.recv_async().await;
        guard.completed = true;
        ReadbackPermit { lock: self }
    }

    fn release(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        release_locked(&mut state);
    }
}

fn release_locked(state: &mut ReadbackLockState) {
    while let Some((_id, tx)) = state.waiters.pop_front() {
        if tx.try_send(()).is_ok() {
            return;
        }
    }
    state.locked = false;
}

pub(super) struct ReadbackPermit<'a> {
    lock: &'a ReadbackLock,
}

impl Drop for ReadbackPermit<'_> {
    fn drop(&mut self) {
        self.lock.release();
    }
}

struct WaiterGuard<'a> {
    lock: &'a ReadbackLock,
    id: u64,
    completed: bool,
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let mut state = self.lock.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = state.waiters.iter().position(|(id, _)| *id == self.id) {
            state.waiters.remove(pos);
        } else {
            // Ownership was already transferred to this waiter; forward it.
            release_locked(&mut state);
        }
    }
}

async fn map_and_read_buffer<T: eunomia::Pod>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    context: &'static str,
) -> KwaversResult<Vec<T>> {
    let buffer_slice = buffer.slice(..);
    let (sender, receiver) = flume::bounded(1);
    buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });

    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    receiver
        .recv_async()
        .await
        .map_err(|e| KwaversError::Io(std::io::Error::other(format!("Failed to map buffer: {e}"))))?
        .map_err(|e| crate::gpu::map_buffer_async_error(context, e))?;

    let _unmap_guard = crate::gpu::mapped_buffer_guard(buffer);
    let data = buffer_slice
        .get_mapped_range()
        .map_err(|error| crate::gpu::map_buffer_range_error(context, error))?;
    let result = eunomia::layout::cast_slice(&data).to_vec();
    drop(data);
    drop(_unmap_guard);
    Ok(result)
}

impl GpuBufferData {
    /// Read buffer data from GPU to CPU.
    ///
    /// Asynchronously reads buffer contents.
    /// If the buffer was created with `MAP_READ`, the buffer is mapped directly.
    /// Otherwise the buffer must have `COPY_SRC` usage and a staging buffer is
    /// allocated lazily and cached for reuse after the first read. Concurrent
    /// calls on the same `GpuBufferData` are serialized so buffer copies,
    /// mappings, and unmappings cannot race. This operation:
    ///
    /// 1. Maps the buffer directly when `MAP_READ` is available, or
    /// 2. Creates a staging buffer with `MAP_READ` + `COPY_DST` usage
    /// 3. Copies GPU buffer to staging buffer
    /// 4. Maps the staging buffer to CPU memory
    /// 5. Returns data as `Vec<T>`
    ///
    /// # Type Parameters
    ///
    /// * `T` - Data type implementing `eunomia::Pod`
    ///
    /// # Arguments
    ///
    /// * `device` - GPU device for staging buffer creation
    /// * `queue` - GPU queue for copy operation
    ///
    /// # Returns
    ///
    /// Returns `Ok(Vec<T>)` with buffer contents, or an error if read fails.
    ///
    /// # Errors
    /// - Returns `KwaversError::System` if the precondition for a System-class constraint is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub async fn read_to_vec<T: eunomia::Pod>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> KwaversResult<Vec<T>> {
        if self.size == 0 {
            return Ok(Vec::new());
        }

        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(KwaversError::System(
                kwavers_core::error::SystemError::InvalidOperation {
                    operation: "GPU buffer readback".to_string(),
                    reason: "Zero-sized element types are not supported".to_string(),
                },
            ));
        }

        if !self.size.is_multiple_of(elem_size) {
            return Err(KwaversError::System(
                kwavers_core::error::SystemError::InvalidOperation {
                    operation: "GPU buffer readback".to_string(),
                    reason: format!(
                        "Buffer byte size {} is not a multiple of element size {}",
                        self.size, elem_size
                    ),
                },
            ));
        }

        if self.usage.contains(wgpu::BufferUsages::MAP_READ) {
            let _permit = self.readback_lock.acquire().await;
            // Flush any queued `write_buffer` staging copy before mapping.
            queue.submit([]);
            return map_and_read_buffer(device, &self.buffer, "primary buffer readback").await;
        }

        if !self.usage.contains(wgpu::BufferUsages::COPY_SRC) {
            return Err(KwaversError::System(
                kwavers_core::error::SystemError::InvalidOperation {
                    operation: "GPU buffer readback".to_string(),
                    reason: "Buffer not created with COPY_SRC usage".to_string(),
                },
            ));
        }

        let _permit = self.readback_lock.acquire().await;
        let staging = self.readback_staging.get_or_init(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging_buffer"),
                size: self.size as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("buffer_read"),
        });

        encoder.copy_buffer_to_buffer(&self.buffer, 0, staging, 0, self.size as u64);

        queue.submit(Some(encoder.finish()));

        map_and_read_buffer(device, staging, "staging buffer readback").await
    }

    /// Read buffer data through a provider-owned context without requiring the
    /// caller to own an async runtime.
    ///
    /// # Errors
    /// - Returns `KwaversError::System` if the readback preconditions are
    ///   violated.
    /// - Propagates any `KwaversError` returned by GPU readback.
    pub fn read_to_vec_in_context<T: eunomia::Pod>(
        &self,
        context: &CoreGpuContext,
    ) -> KwaversResult<Vec<T>> {
        pollster::block_on(self.read_to_vec(context.device(), context.queue()))
    }

    /// Read buffer data through a provider-owned device without requiring the
    /// caller to own an async runtime.
    ///
    /// # Errors
    /// - Returns `KwaversError::System` if the readback preconditions are
    ///   violated.
    /// - Propagates any `KwaversError` returned by GPU readback.
    pub fn read_to_vec_on_device<T: eunomia::Pod>(
        &self,
        device: &GpuDevice,
    ) -> KwaversResult<Vec<T>> {
        pollster::block_on(self.read_to_vec(device.wgpu_device(), device.wgpu_queue()))
    }
}
