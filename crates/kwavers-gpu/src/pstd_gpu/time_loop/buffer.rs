//! Packed source/sensor buffer helpers and run-cache management.
//!
//! SRP: changes when GPU buffer packing or cache invalidation policy changes.

use super::super::pipeline::{
    capacity::{check_byte_counts, BufferNeed, StorageBufferLimits, ELEMENT_BYTES},
    PstdBindGroupProvider, PstdBufferProvider, WgpuPstdBindGroupFactory, WgpuPstdBufferFactory,
};
use super::super::state::{PstdRunInputs, PstdRunScalars, WgpuPstdState};
use super::commands::{PstdCommandProvider, WgpuPstdCommandProvider};
use kwavers_core::error::KwaversResult;

/// Shared with the command-batch and the shader source-index contract.
pub(in crate::pstd_gpu) const VELOCITY_WINDOW: usize = 32;

const EMPTY_STORAGE_BUFFER_U32: [u32; 1] = [0];

pub(super) fn packed_signal_len(n_points: usize, signal_len: usize) -> usize {
    n_points.max(1) + signal_len.max(1)
}

/// Return `(sensor_trace_len, total_output_len)` for one run-cache layout.
pub(super) fn output_storage_lengths(
    n_sensors: usize,
    nt: usize,
    total_points: usize,
    records_peak_pressure: bool,
) -> (usize, usize) {
    let sensor_trace_len = n_sensors.max(1) * nt;
    let total_output_len = sensor_trace_len
        + if records_peak_pressure {
            total_points
        } else {
            0
        };
    (sensor_trace_len, total_output_len)
}

/// Rebuild the packed buffer from scratch for a cache miss.
pub(super) fn rewrite_packed_source_buffer(
    buffer: &mut Vec<f32>,
    indices: &[u32],
    signals: &[f32],
) {
    let packed_len = packed_signal_len(indices.len(), signals.len());
    buffer.clear();
    buffer.reserve(packed_len.saturating_sub(buffer.capacity()));
    for &idx in indices {
        buffer.push(f32::from_bits(idx));
    }
    buffer.resize(indices.len().max(1), 0.0);
    if signals.is_empty() {
        buffer.push(0.0);
    } else {
        buffer.extend_from_slice(signals);
    }
}

/// Overwrite only the signal tail for a cache hit.
pub(super) fn overwrite_packed_signal_tail(
    buffer: &mut Vec<f32>,
    prefix_len: usize,
    signals: &[f32],
) {
    let required_len = prefix_len + signals.len().max(1);
    if buffer.len() != required_len {
        buffer.resize(required_len, 0.0);
    }
    if signals.is_empty() {
        buffer[prefix_len] = 0.0;
    } else {
        buffer[prefix_len..prefix_len + signals.len()].copy_from_slice(signals);
    }
}

impl WgpuPstdState {
    pub(super) fn ensure_field_staging_buffer(&mut self, total_points: usize) {
        if self.run_cache.field_staging_buf.is_none() {
            let buffers = WgpuPstdBufferFactory::new(self.context.device());
            self.run_cache.field_staging_buf =
                Some(buffers.map_read_buffer::<f32>(total_points, "final_field_staging"));
        }
    }

    pub(super) fn build_run_cache(&mut self, scalars: PstdRunScalars, inputs: &PstdRunInputs<'_>) {
        let n_sensors = inputs.sensor_indices.len();
        let records_peak_pressure = inputs.output_request.includes_peak_pressure();
        rewrite_packed_source_buffer(
            &mut self.scratch_source_data,
            inputs.source_indices,
            inputs.source_signals,
        );
        rewrite_packed_source_buffer(&mut self.scratch_vel_x_data, inputs.vel_x_indices, &[]);
        self.scratch_vel_x_data.resize(
            packed_signal_len(
                inputs.vel_x_indices.len(),
                inputs.vel_x_indices.len() * scalars.nt.min(VELOCITY_WINDOW),
            ),
            0.0,
        );

        let si_data: &[u32] = if inputs.sensor_indices.is_empty() {
            &EMPTY_STORAGE_BUFFER_U32
        } else {
            inputs.sensor_indices
        };
        let buffers = WgpuPstdBufferFactory::new(self.context.device());
        let (sensor_len, output_storage_len) = output_storage_lengths(
            n_sensors,
            scalars.nt,
            scalars.total_points(),
            records_peak_pressure,
        );

        self.run_cache.sensor_indices_buf = Some(buffers.static_storage(si_data, "sensor_indices"));
        self.run_cache.sensor_data_buf =
            Some(buffers.read_write_storage::<f32>(output_storage_len, "sensor_data"));
        self.run_cache.source_data_buf =
            Some(buffers.upload_storage(&self.scratch_source_data, "source_data"));
        self.run_cache.vel_x_data_buf =
            Some(buffers.upload_storage(&self.scratch_vel_x_data, "vel_x_data"));
        self.run_cache.staging_buf =
            Some(buffers.map_read_buffer::<f32>(sensor_len, "sensor_staging"));

        let buf_si = self.run_cache.sensor_indices_buf.as_ref().unwrap();
        let buf_sd = self.run_cache.sensor_data_buf.as_ref().unwrap();
        let buf_src = self.run_cache.source_data_buf.as_ref().unwrap();
        let buf_vel = self.run_cache.vel_x_data_buf.as_ref().unwrap();

        let bind_groups = WgpuPstdBindGroupFactory::new(self.context.device());
        self.run_cache.bg_sensor = Some(bind_groups.bind_group(
            "bg_sensor_run",
            &self.layouts.sensor,
            [
                &self.pml_shift_buffers.pml_sgx,
                &self.pml_shift_buffers.pml_sgy,
                &self.pml_shift_buffers.pml_sgz,
                &self.pml_shift_buffers.pml_xyz,
                &self.pml_shift_buffers.shifts_all,
                buf_si,
                buf_sd,
                buf_src,
            ],
        ));
        self.run_cache.bg_sensor_vel = Some(bind_groups.bind_group(
            "bg_sensor_vel_run",
            &self.layouts.sensor,
            [
                &self.pml_shift_buffers.pml_sgx,
                &self.pml_shift_buffers.pml_sgy,
                &self.pml_shift_buffers.pml_sgz,
                &self.pml_shift_buffers.pml_xyz,
                &self.pml_shift_buffers.shifts_all,
                buf_si,
                buf_sd,
                buf_vel,
            ],
        ));

        self.run_cache.sensor_indices.clear();
        self.run_cache
            .sensor_indices
            .extend_from_slice(inputs.sensor_indices);
        self.run_cache.source_indices.clear();
        self.run_cache
            .source_indices
            .extend_from_slice(inputs.source_indices);
        self.run_cache.vel_x_indices.clear();
        self.run_cache
            .vel_x_indices
            .extend_from_slice(inputs.vel_x_indices);
        self.run_cache.output_storage_len = output_storage_len;
        self.run_cache.peak_offset = sensor_len;
        self.run_cache.records_peak_pressure = records_peak_pressure;
    }

    pub(super) fn refresh_pressure_signal_tail(
        &mut self,
        source_signals: &[f32],
        n_src_safe: usize,
    ) {
        overwrite_packed_signal_tail(&mut self.scratch_source_data, n_src_safe, source_signals);
        let commands = WgpuPstdCommandProvider::new(self.device(), self.queue());
        commands.write_buffer(
            self.run_cache.source_data_buf.as_ref().expect("cache hit"),
            (n_src_safe * std::mem::size_of::<f32>()) as u64,
            &self.scratch_source_data[n_src_safe..],
        );
    }
}

/// Inventory every buffer [`build_run_cache`] and
/// [`ensure_field_staging_buffer`] create, with the same lengths, and the
/// subject naming the run for an overflowing count.
///
/// Lengths mirror `output_storage_lengths` and `packed_signal_len` above;
/// all counts are computed in `u64` with checked arithmetic so a
/// degenerate run length is refused instead of panicking on host-side
/// `usize` overflow. Keep this inventory next to the cache builder: a
/// buffer added there belongs here too.
pub(in crate::pstd_gpu) fn run_buffer_needs(
    scalars: PstdRunScalars,
    inputs: &PstdRunInputs<'_>,
) -> (Vec<BufferNeed>, String) {
    let as_u64 = |value: usize| u64::try_from(value).ok();
    let element_bytes =
        |elements: Option<u64>| elements.and_then(|elements| elements.checked_mul(ELEMENT_BYTES));

    let n_sensors = inputs.sensor_indices.len();
    let sensors_or_one = as_u64(n_sensors.max(1));
    let steps = as_u64(scalars.nt);
    let sensor_traces =
        sensors_or_one.and_then(|sensors| steps.and_then(|nt| sensors.checked_mul(nt)));
    let total_points = as_u64(scalars.nx)
        .and_then(|nx| as_u64(scalars.ny).and_then(|ny| nx.checked_mul(ny)))
        .and_then(|plane| as_u64(scalars.nz).and_then(|nz| plane.checked_mul(nz)));
    let records_peak_pressure = inputs.output_request.includes_peak_pressure();
    let output_storage = sensor_traces.and_then(|traces| {
        if records_peak_pressure {
            total_points.and_then(|points| traces.checked_add(points))
        } else {
            Some(traces)
        }
    });
    let packed = |indices: usize, signals: usize| {
        as_u64(indices.max(1))
            .and_then(|prefix| as_u64(signals.max(1)).and_then(|tail| prefix.checked_add(tail)))
    };

    let mut needs = vec![
        BufferNeed {
            name: "sensor_indices",
            bytes: element_bytes(sensors_or_one),
            storage_bound: true,
        },
        BufferNeed {
            name: "sensor_data",
            bytes: element_bytes(output_storage),
            storage_bound: true,
        },
        BufferNeed {
            name: "source_data",
            bytes: element_bytes(packed(
                inputs.source_indices.len(),
                inputs.source_signals.len(),
            )),
            storage_bound: true,
        },
        BufferNeed {
            name: "vel_x_data",
            bytes: element_bytes(
                inputs
                    .vel_x_indices
                    .len()
                    .checked_mul(scalars.nt.min(VELOCITY_WINDOW))
                    .and_then(|window| packed(inputs.vel_x_indices.len(), window)),
            ),
            storage_bound: true,
        },
        BufferNeed {
            name: "sensor_staging",
            bytes: element_bytes(sensor_traces),
            storage_bound: false,
        },
    ];
    if inputs.output_request.includes_final_fields() || records_peak_pressure {
        needs.push(BufferNeed {
            name: "final_field_staging",
            bytes: element_bytes(total_points),
            storage_bound: false,
        });
    }
    let subject = format!("of a run with {n_sensors} sensors and {} steps", scalars.nt);
    (needs, subject)
}

/// Check the buffers a run sizes before the provider creates any of them.
///
/// # Errors
///
/// [`KwaversError::ResourceLimitExceeded`] naming the buffer, the bytes it
/// needs, and the limit it exceeds; the same variant when an element or
/// byte count of a buffer overflows.
pub(in crate::pstd_gpu) fn check_run_buffer_capacity(
    scalars: PstdRunScalars,
    inputs: &PstdRunInputs<'_>,
    limits: &StorageBufferLimits,
) -> KwaversResult<()> {
    let (needs, subject) = run_buffer_needs(scalars, inputs);
    check_byte_counts(&needs, limits, &subject)
}

#[cfg(test)]
mod tests;
