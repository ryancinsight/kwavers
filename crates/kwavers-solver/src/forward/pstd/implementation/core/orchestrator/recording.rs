//! Solver-owned spatial sampling for Cartesian PSTD velocity.
use super::PSTDSolver;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::{Complex64, Fft3dInOutExt};
use std::f64::consts::PI;

/// Real Fourier interpolation of a periodic half-cell shift. An even-grid
/// Nyquist mode projects to zero under the real half-cell interpolant.
fn half_cell_phases(n: usize) -> Vec<Complex64> {
    (0..n)
        .map(|i| {
            if n % 2 == 0 && i == n / 2 {
                return Complex64::new(0.0, 0.0);
            }
            let mode = if i <= n / 2 {
                i as f64
            } else {
                i as f64 - n as f64
            };
            let phase = -PI * mode / n as f64;
            Complex64::new(phase.cos(), phase.sin())
        })
        .collect()
}

impl PSTDSolver {
    /// Record velocity using the native spatial layout; only requested
    /// collocated outputs use FFTs. Reuse the existing velocity-spectrum and
    /// real gradient scratch after the propagator has consumed their contents.
    pub(crate) fn record_current_velocity(&mut self) -> KwaversResult<()> {
        if !self.sensor_recorder.needs_velocity() {
            return Ok(());
        }
        self.sensor_recorder.enable_spectral_intensity()?;
        let ux = &self.fields.ux;
        let uy = &self.fields.uy;
        let uz = &self.fields.uz;
        if !self.sensor_recorder.needs_spatial_collocation() {
            return self.sensor_recorder.record_velocity_step(ux, uy, uz);
        }
        if self.as_ctx.is_some() {
            return Err(KwaversError::InvalidInput(
                "Cartesian Fourier velocity collocation is not supported for axisymmetric PSTD"
                    .to_owned(),
            ));
        }
        let dims = [self.grid.nx, self.grid.ny, self.grid.nz];
        let phases = self
            .recording_half_cell_phases
            .get_or_insert_with(|| dims.map(half_cell_phases));
        let fft = &self.fft;
        let spectrum = &mut self.ux_k;
        let scratch = &mut self.dpx;
        self.sensor_recorder.record_velocity_step_with_collocation(
            ux,
            uy,
            uz,
            |axis, field, indices, buffer, col| {
                if dims[axis] == 1 {
                    for (row, &(i, j, k)) in indices.iter().enumerate() {
                        buffer[[row, col]] = field[[i, j, k]];
                    }
                    return;
                }
                fft.forward_r2c_into(field, spectrum);
                let [nx, ny, nz_c] = spectrum.shape();
                for i in 0..nx {
                    for j in 0..ny {
                        for k in 0..nz_c {
                            let index = [i, j, k][axis];
                            spectrum[[i, j, k]] *= phases[axis][index];
                        }
                    }
                }
                fft.inverse_c2r_into(spectrum, scratch);
                for (row, &(i, j, k)) in indices.iter().enumerate() {
                    buffer[[row, col]] = scratch[[i, j, k]];
                }
            },
        )
    }
}
