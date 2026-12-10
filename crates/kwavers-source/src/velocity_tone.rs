//! Coordinate-keyed, stateless velocity excitation. Geometry and coefficients
//! scale with the active aperture, not simulation duration.

use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Time, Velocity};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_signal::waveform::sine_wave::HarmonicCarrier;
use std::{ops::Range, sync::Arc};

/// Physical coefficients at one XYZ grid coordinate.
#[derive(Clone, Copy, Debug)]
pub struct VelocityTonePoint {
    pub position: [usize; 3],
    pub weight: Dimensionless<f64>,
    pub amplitude: [Velocity<f64>; 3],
    /// Initial phase of each component in radians.
    pub phase: [Angle<f64>; 3],
}

#[derive(Clone, Copy, Debug)]
struct TonePoint {
    position: [usize; 3],
    weight: f64,
    sine_gain: [f64; 3],
    cosine_gain: [f64; 3],
}

/// A CW velocity aperture with a sample-index gate and absolute phase clock.
#[derive(Clone, Debug)]
pub struct GridVelocityTone {
    carrier: HarmonicCarrier,
    shape: [usize; 3],
    origin: [usize; 3],
    active: Range<usize>,
    points: Arc<[TonePoint]>,
}

impl GridVelocityTone {
    /// Build one canonical aperture from points in any input order.
    ///
    /// # Errors
    /// Rejects invalid frequency, empty gate/aperture, duplicate/out-of-bounds
    /// coordinates, and nonfinite physical coefficients.
    pub fn new(
        grid: &kwavers_grid::Grid,
        frequency: Frequency<f64>,
        active: Range<usize>,
        points: impl IntoIterator<Item = VelocityTonePoint>,
    ) -> KwaversResult<Self> {
        let shape = [grid.nx, grid.ny, grid.nz];
        let carrier = HarmonicCarrier::new(frequency)?;
        let mut prepared = Vec::new();
        if active.is_empty() {
            return Err(invalid("velocity tone sample gate is empty"));
        }
        for point in points {
            let weight = *point.weight.as_base();
            if !weight.is_finite()
                || weight == 0.0
                || point.position.iter().zip(shape).any(|(&i, n)| i >= n)
                || point.amplitude.iter().any(|v| !v.as_base().is_finite())
                || point.phase.iter().any(|v| !v.as_base().is_finite())
            {
                return Err(invalid("invalid velocity tone point"));
            }
            let phase = point.phase.map(|phase| phase.as_base().sin_cos());
            let amplitude = point.amplitude.map(|velocity| *velocity.as_base());
            let point = TonePoint {
                position: point.position,
                weight,
                sine_gain: std::array::from_fn(|axis| amplitude[axis] * phase[axis].1),
                cosine_gain: std::array::from_fn(|axis| amplitude[axis] * phase[axis].0),
            };
            if (0..3).any(|axis| {
                !(point.sine_gain[axis].abs() + point.cosine_gain[axis].abs()).is_finite()
            }) {
                return Err(invalid("velocity tone component envelope is not finite"));
            }
            prepared.push(point);
        }
        prepared.sort_unstable_by_key(|p| [p.position[2], p.position[1], p.position[0]]);
        if prepared.is_empty() || prepared.windows(2).any(|w| w[0].position == w[1].position) {
            return Err(invalid(
                "velocity tone aperture is empty or repeats a coordinate",
            ));
        }
        Ok(Self {
            carrier,
            shape,
            origin: [0; 3],
            active,
            points: prepared.into(),
        })
    }

    /// Translate an aperture into a larger padded grid without reordering rows.
    ///
    /// # Errors
    /// Rejects padding when the old grid would not fit in the new shape.
    pub fn translated(&self, shape: [usize; 3], offset: [usize; 3]) -> KwaversResult<Self> {
        for axis in 0..3 {
            if self.shape[axis] > shape[axis].saturating_sub(offset[axis]) {
                return Err(invalid(
                    "velocity tone aperture does not fit the padded grid",
                ));
            }
        }
        let mut translated = self.clone();
        translated.shape = shape;
        translated.origin = std::array::from_fn(|axis| self.origin[axis] + offset[axis]);
        Ok(translated)
    }

    /// Shape this aperture addresses.
    #[must_use]
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Active XYZ coordinates with their signed mask weights in k-Wave order.
    pub fn points(&self) -> impl ExactSizeIterator<Item = (usize, usize, usize, f64)> + '_ {
        self.points.iter().map(|p| {
            (
                p.position[0] + self.origin[0],
                p.position[1] + self.origin[1],
                p.position[2] + self.origin[2],
                p.weight,
            )
        })
    }

    /// Conservative bound on |v| for each component at this point.
    ///
    /// # Panics
    /// Panics for an index outside the aperture.
    #[must_use]
    pub fn row_amplitude_bounds(&self, row: usize) -> [f64; 3] {
        let p = &self.points[row];
        std::array::from_fn(|axis| p.sine_gain[axis].abs() + p.cosine_gain[axis].abs())
    }

    /// Whether the prepared aperture drives either transverse component.
    #[must_use]
    pub fn has_transverse_drive(&self) -> bool {
        self.points
            .iter()
            .any(|p| (1..3).any(|a| p.sine_gain[a] != 0.0 || p.cosine_gain[a] != 0.0))
    }

    /// Validate all active phases for the solver clock before starting it.
    ///
    /// # Errors
    /// Returns an error for a nonpositive or nonfinite timestep, or if the
    /// last active phase overflows; all earlier nonnegative times then also fit.
    pub fn validate_clock(&self, dt: Time<f64>, steps: usize) -> KwaversResult<()> {
        if !dt.as_base().is_finite() || *dt.as_base() <= 0.0 {
            return Err(invalid("velocity tone needs a finite positive timestep"));
        }
        let end = self.active.end.min(steps);
        if end > self.active.start
            && !self
                .carrier
                .phase_is_finite(Time::from_base((end - 1) as f64 * dt.as_base()))
        {
            return Err(invalid(
                "velocity tone phase overflows at the end of the active interval",
            ));
        }
        Ok(())
    }

    /// Snapshot the carrier once, only if the gate is active.
    ///
    /// # Errors
    /// Returns a validation error if the active phase is not finite.
    pub fn frame(
        &self,
        step: usize,
        time: Time<f64>,
    ) -> KwaversResult<Option<VelocityToneFrame<'_>>> {
        if !self.active.contains(&step) {
            return Ok(None);
        }
        let (sine, cosine) = self.carrier.quadratures(time)?;
        Ok(Some(VelocityToneFrame {
            points: &self.points,
            sine,
            cosine,
        }))
    }
}

fn invalid(message: &str) -> KwaversError {
    KwaversError::InvalidInput(message.to_owned())
}

/// Borrowed view of one active timestep. It owns no waveform array.
pub struct VelocityToneFrame<'a> {
    points: &'a [TonePoint],
    sine: f64,
    cosine: f64,
}

impl VelocityToneFrame<'_> {
    /// Evaluate one row in canonical aperture order, in SI m/s.
    ///
    /// # Panics
    /// Panics if the row index is outside the aperture.
    #[inline]
    #[must_use]
    pub fn row(&self, index: usize) -> [f64; 3] {
        let point = &self.points[index];
        std::array::from_fn(|axis| {
            point.sine_gain[axis].mul_add(self.sine, point.cosine_gain[axis] * self.cosine)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_gate_and_overflow_before_frame_evaluation() {
        let grid = kwavers_grid::Grid::new(2, 1, 1, 1e-3, 1e-3, 1e-3).unwrap();
        let point = VelocityTonePoint {
            position: [1, 0, 0],
            weight: Dimensionless::from_base(0.5),
            amplitude: [1.0, 0.0, 0.0].map(Velocity::from_base),
            phase: [Angle::from_base(std::f64::consts::FRAC_PI_2); 3],
        };
        let tone =
            GridVelocityTone::new(&grid, Frequency::from_base(1e307), 1..4, [point]).unwrap();
        assert!(tone.validate_clock(Time::from_base(1.0), 3).is_ok());
        assert!(tone.validate_clock(Time::from_base(1.0), 4).is_err());
        assert!(tone
            .frame(0, Time::from_base(f64::INFINITY))
            .unwrap()
            .is_none());
        assert!(tone.frame(3, Time::from_base(3.0)).is_err());
        assert!(tone
            .frame(4, Time::from_base(f64::INFINITY))
            .unwrap()
            .is_none());
        let finite = tone.frame(1, Time::from_base(0.0)).unwrap().unwrap();
        assert_eq!(finite.row(0), [1.0, 0.0, 0.0]);
        assert!(
            GridVelocityTone::new(&grid, Frequency::from_base(1.0), 1..4, [point, point]).is_err()
        );
        let moved = tone.translated([4, 3, 1], [2, 2, 0]).unwrap();
        assert_eq!(moved.points().collect::<Vec<_>>(), [(3, 2, 0, 0.5)]);
        assert!(tone.translated([4, 3, 1], [3, 2, 0]).is_err());
    }
}
