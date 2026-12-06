//! Versioned, bit-preserving recorder history for acoustic checkpoints.
use super::SensorRecorder;
use kwavers_core::error::{KwaversError, KwaversResult};
use std::io::{Cursor, Read, Write};

fn invalid(message: &str) -> KwaversError {
    KwaversError::InvalidInput(message.to_owned())
}

fn put(w: &mut impl Write, n: usize) -> KwaversResult<()> {
    w.write_all(&(n as u64).to_le_bytes())?;
    Ok(())
}

fn get(r: &mut impl Read) -> KwaversResult<usize> {
    let mut bytes = [0; 8];
    r.read_exact(&mut bytes)?;
    usize::try_from(u64::from_le_bytes(bytes)).map_err(|_| invalid("recorder integer overflow"))
}

fn write_values<'a>(
    w: &mut impl Write,
    values: impl Iterator<Item = &'a f64>,
) -> KwaversResult<()> {
    for value in values {
        w.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn read_values<'a>(
    r: &mut impl Read,
    values: impl Iterator<Item = &'a mut f64>,
) -> KwaversResult<()> {
    for value in values {
        let mut bytes = [0; 8];
        r.read_exact(&mut bytes)?;
        *value = f64::from_le_bytes(bytes);
    }
    Ok(())
}

fn expect(r: &mut impl Read, n: usize) -> KwaversResult<()> {
    if get(r)? != n {
        return Err(invalid("recorder checkpoint configuration mismatch"));
    }
    Ok(())
}

impl SensorRecorder {
    /// Reject legacy pressure-only snapshots when additional history is needed.
    ///
    /// # Errors
    /// Returns an error when a legacy snapshot cannot reproduce this recorder.
    pub fn validate_legacy_checkpoint(&self) -> KwaversResult<()> {
        if self.needs_velocity() || self.stats.is_some() {
            return Err(invalid(
                "legacy checkpoint lacks velocity or statistics history",
            ));
        }
        Ok(())
    }

    /// Serialize the committed sample prefix and accumulator state.
    ///
    /// # Errors
    /// Rejects a partially committed recording transaction or an IO failure.
    pub fn write_history(&self, w: &mut impl Write) -> KwaversResult<()> {
        if self.pending_velocity_step.is_some() {
            return Err(invalid(
                "checkpoint during an incomplete velocity transaction",
            ));
        }
        w.write_all(b"KWR1")?;
        put(w, self.expected_steps)?;
        put(w, self.next_step)?;
        put(w, usize::from(self.spectral_intensity))?;
        put(w, self.sensor_indices.len())?;
        for &(i, j, k) in &self.sensor_indices {
            put(w, i)?;
            put(w, j)?;
            put(w, k)?;
        }
        let mut fields: Vec<_> = self.record_spec.iter().map(|f| f.kwave_name()).collect();
        fields.sort_unstable();
        put(w, fields.len())?;
        for field in fields {
            put(w, field.len())?;
            w.write_all(field.as_bytes())?;
        }
        for buffer in [
            &self.pressure,
            &self.ux_data,
            &self.uy_data,
            &self.uz_data,
            &self.ux_non_staggered_data,
            &self.uy_non_staggered_data,
            &self.uz_non_staggered_data,
            &self.ix_data,
            &self.iy_data,
            &self.iz_data,
        ] {
            put(w, usize::from(buffer.is_some()))?;
            if let Some(buffer) = buffer {
                for row in 0..self.sensor_indices.len() {
                    for col in 0..self.next_step {
                        w.write_all(&buffer[[row, col]].to_le_bytes())?;
                    }
                }
            }
        }
        for sum in [&self.ix_sum, &self.iy_sum, &self.iz_sum] {
            put(w, usize::from(sum.is_some()))?;
            if let Some(sum) = sum {
                write_values(w, sum.iter())?;
            }
        }
        put(w, usize::from(self.stats.is_some()))?;
        if let Some(stats) = &self.stats {
            put(w, stats.time_step_count)?;
            for field in [
                &stats.p_max,
                &stats.p_min,
                &stats.p_squared_sum,
                &stats.p_final,
            ] {
                for n in field.shape() {
                    put(w, n)?;
                }
                write_values(w, field.iter())?;
            }
        }
        for stats in [&self.ux_stats, &self.uy_stats, &self.uz_stats] {
            put(w, usize::from(stats.is_some()))?;
            if let Some(stats) = stats {
                put(w, stats.time_step_count)?;
                for field in [&stats.u_max, &stats.u_min, &stats.u_squared_sum] {
                    for n in field.shape() {
                        put(w, n)?;
                    }
                    write_values(w, field.iter())?;
                }
            }
        }
        Ok(())
    }

    /// Restore complete recorder history into a matching configuration.
    ///
    /// A staging recorder makes rejection transactional. No allocation is
    /// based on untrusted dimensions from the checkpoint.
    ///
    /// # Errors
    /// Rejects incompatible configuration, truncation and trailing data.
    pub fn restore_history(&mut self, bytes: &[u8]) -> KwaversResult<()> {
        let mut staged = self.clone();
        staged.reset();
        let mut r = Cursor::new(bytes);
        let mut magic = [0; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"KWR1" {
            return Err(invalid("invalid recorder checkpoint format"));
        }
        expect(&mut r, staged.expected_steps)?;
        let count = get(&mut r)?;
        if !staged.sensor_indices.is_empty() && count > staged.expected_steps {
            return Err(invalid("recorder checkpoint sample count exceeds capacity"));
        }
        match get(&mut r)? {
            0 if !staged.spectral_intensity => {}
            1 => staged.enable_spectral_intensity()?,
            _ => return Err(invalid("recorder intensity mode mismatch")),
        }
        expect(&mut r, staged.sensor_indices.len())?;
        for &(i, j, k) in &staged.sensor_indices {
            expect(&mut r, i)?;
            expect(&mut r, j)?;
            expect(&mut r, k)?;
        }
        let mut fields: Vec<_> = staged.record_spec.iter().map(|f| f.kwave_name()).collect();
        fields.sort_unstable();
        expect(&mut r, fields.len())?;
        for field in fields {
            expect(&mut r, field.len())?;
            let mut name = vec![0; field.len()];
            r.read_exact(&mut name)?;
            if name != field.as_bytes() {
                return Err(invalid("recorder checkpoint field mismatch"));
            }
        }
        for buffer in [
            &mut staged.pressure,
            &mut staged.ux_data,
            &mut staged.uy_data,
            &mut staged.uz_data,
            &mut staged.ux_non_staggered_data,
            &mut staged.uy_non_staggered_data,
            &mut staged.uz_non_staggered_data,
            &mut staged.ix_data,
            &mut staged.iy_data,
            &mut staged.iz_data,
        ] {
            expect(&mut r, usize::from(buffer.is_some()))?;
            if let Some(buffer) = buffer {
                for row in 0..staged.sensor_indices.len() {
                    for col in 0..count {
                        let mut bytes = [0; 8];
                        r.read_exact(&mut bytes)?;
                        buffer[[row, col]] = f64::from_le_bytes(bytes);
                    }
                }
            }
        }
        for sum in [&mut staged.ix_sum, &mut staged.iy_sum, &mut staged.iz_sum] {
            expect(&mut r, usize::from(sum.is_some()))?;
            if let Some(sum) = sum {
                read_values(&mut r, sum.iter_mut())?;
            }
        }
        expect(&mut r, usize::from(staged.stats.is_some()))?;
        if let Some(stats) = &mut staged.stats {
            stats.time_step_count = get(&mut r)?;
            for field in [
                &mut stats.p_max,
                &mut stats.p_min,
                &mut stats.p_squared_sum,
                &mut stats.p_final,
            ] {
                for n in field.shape() {
                    expect(&mut r, n)?;
                }
                read_values(&mut r, field.iter_mut())?;
            }
        }
        for stats in [
            &mut staged.ux_stats,
            &mut staged.uy_stats,
            &mut staged.uz_stats,
        ] {
            expect(&mut r, usize::from(stats.is_some()))?;
            if let Some(stats) = stats {
                stats.time_step_count = get(&mut r)?;
                for field in [&mut stats.u_max, &mut stats.u_min, &mut stats.u_squared_sum] {
                    for n in field.shape() {
                        expect(&mut r, n)?;
                    }
                    read_values(&mut r, field.iter_mut())?;
                }
            }
        }
        if r.position() != bytes.len() as u64 {
            return Err(invalid("trailing recorder checkpoint data"));
        }
        staged.next_step = count;
        *self = staged;
        Ok(())
    }
}
