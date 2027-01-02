//! PSTD command and queue provider contracts.

/// Provider contract for run-loop command and queue operations.
pub(in crate::pstd_gpu) trait PstdCommandProvider {
    /// Provider-owned buffer type.
    type Buffer;

    /// Clear a device buffer range and submit the command.
    fn clear_buffer(&self, buffer: &Self::Buffer, size_bytes: u64, label: &'static str);

    /// Copy a device buffer range into a staging range and submit the command.
    fn copy_buffer_region(
        &self,
        source: &Self::Buffer,
        source_offset_bytes: u64,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
        size_bytes: u64,
        label: &'static str,
    );

    /// Read a mapped staging buffer range into host scalars.
    fn read_mapped<T>(&self, buffer: &Self::Buffer, size_bytes: u64) -> Vec<T>
    where
        T: eunomia::Pod;

    /// Write host scalar data into a provider-owned buffer.
    fn write_buffer<T>(&self, buffer: &Self::Buffer, offset_bytes: u64, data: &[T])
    where
        T: eunomia::Pod;

    /// Wait for provider work to complete.
    fn poll_wait(&self);
}

/// WGPU PSTD command and queue provider.
pub(in crate::pstd_gpu) struct WgpuPstdCommandProvider<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
}

impl<'a> WgpuPstdCommandProvider<'a> {
    /// Create a WGPU command provider for PSTD run-loop operations.
    #[must_use]
    pub(in crate::pstd_gpu) const fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> Self {
        Self { device, queue }
    }
}

impl PstdCommandProvider for WgpuPstdCommandProvider<'_> {
    type Buffer = wgpu::Buffer;

    fn clear_buffer(&self, buffer: &Self::Buffer, size_bytes: u64, label: &'static str) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.clear_buffer(buffer, 0, Some(size_bytes));
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    fn copy_buffer_region(
        &self,
        source: &Self::Buffer,
        source_offset_bytes: u64,
        destination: &Self::Buffer,
        destination_offset_bytes: u64,
        size_bytes: u64,
        label: &'static str,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.copy_buffer_to_buffer(
            source,
            source_offset_bytes,
            destination,
            destination_offset_bytes,
            size_bytes,
        );
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    fn read_mapped<T>(&self, buffer: &Self::Buffer, size_bytes: u64) -> Vec<T>
    where
        T: eunomia::Pod,
    {
        let slice = buffer.slice(..size_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.poll_wait();
        rx.recv()
            .expect("invariant: WGPU map callback must run after provider poll_wait")
            .expect("PSTD staging buffer map failed");
        let mapped = slice
            .get_mapped_range()
            .expect("invariant: successful map callback yields an accessible PSTD buffer range");
        let result = eunomia::layout::cast_slice(&mapped).to_vec();
        drop(mapped);
        buffer.unmap();
        result
    }

    fn write_buffer<T>(&self, buffer: &Self::Buffer, offset_bytes: u64, data: &[T])
    where
        T: eunomia::Pod,
    {
        self.queue
            .write_buffer(buffer, offset_bytes, eunomia::layout::cast_slice(data));
    }

    fn poll_wait(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

#[cfg(test)]
mod tests {
    use super::{PstdCommandProvider, WgpuPstdCommandProvider};

    #[test]
    fn pstd_command_provider_is_generic_over_provider_trait() {
        fn assert_provider<P>()
        where
            P: PstdCommandProvider + 'static,
        {
            let _ = core::mem::size_of::<P::Buffer>();
        }

        assert_provider::<WgpuPstdCommandProvider<'static>>();
    }
}
