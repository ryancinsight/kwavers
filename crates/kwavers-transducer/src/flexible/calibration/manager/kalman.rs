//! Synchronous external tracking for independent flexible array elements.

use super::super::{calibration_epoch, Instant, Length, Point, Position};
use super::{CalibrationManager, KalmanState};
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use tyche_core::uncertainty::kalman::{
    si::{
        observation_variance, AccelerationVariance, Area, AxisCovariance, CrossCovariance, Motion,
        Velocity, VelocityVariance,
    },
    KalmanError,
};

/// Discrete acceleration variance in m²/s⁴ (#1356).
const ACCEL_VARIANCE: AccelerationVariance<f64> = AccelerationVariance::from_base(0.01);

fn numerical(error: KalmanError) -> KwaversError {
    KwaversError::Numerical(NumericalError::SolverFailed {
        method: "Constant velocity tracking".to_owned(),
        reason: format!("{error:?}"),
    })
}

impl CalibrationManager {
    pub(super) fn kalman_filter_update(
        &mut self,
        measurements: &[Point],
        sigma: Length<f64>,
        timestamp: Instant<f64>,
    ) -> KwaversResult<Vec<Point>> {
        let count = measurements.len();
        if count == 0
            || self
                .kalman_state
                .as_ref()
                .is_some_and(|s| s.tracks.len() != count)
        {
            return Err(KwaversError::Shape(
                "expected a fixed nonempty N × 3 tracking frame".to_owned(),
            ));
        }
        let variance = observation_variance(sigma).map_err(|_| {
            KwaversError::InvalidInput("invalid tracking standard deviation".to_owned())
        })?;
        let step = if self.kalman_state.is_none() && timestamp == calibration_epoch() {
            None
        } else {
            Some(
                timestamp
                    .duration_since(self.last_calibration_time)
                    .map_err(|_| {
                        KwaversError::InvalidInput("tracking time must advance".to_owned())
                    })?,
            )
        };
        // P₀ = I, F and Q repeat the same 2×2 block on every axis.
        // H selects positions and R = σ²I. Means differ, gains do not.
        let mut initial = None;
        let state = if let Some(previous) = &mut self.kalman_state {
            previous
        } else {
            let zero = Motion {
                position: [Position::from_base(0.0); 3],
                velocity: [Velocity::from_base(0.0); 3],
            };
            initial.insert(KalmanState {
                tracks: vec![zero; count],
                spare: vec![zero; count],
                covariance: AxisCovariance::new(
                    Area::from_base(1.0),
                    CrossCovariance::from_base(0.0),
                    VelocityVariance::from_base(1.0),
                )
                .map_err(numerical)?,
            })
        };
        let correction = match step {
            None => state.covariance.observe(variance),
            Some(dt) => state
                .covariance
                .step(dt.into_time(), ACCEL_VARIANCE, variance),
        }
        .map_err(numerical)?;

        for ((&prior, next), &observation) in
            state.tracks.iter().zip(&mut state.spare).zip(measurements)
        {
            if !observation.iter().all(|x| x.as_base().is_finite()) {
                return Err(KwaversError::InvalidInput(
                    "non-finite tracking observation".to_owned(),
                ));
            }
            *next = correction.apply(prior, observation).map_err(numerical)?;
        }
        // Allocate only the independent snapshot once every observation has passed.
        let positions = state.spare.iter().map(|track| track.position).collect();
        state.covariance = correction.posterior();
        core::mem::swap(&mut state.tracks, &mut state.spare);
        if initial.is_some() {
            self.kalman_state = initial;
        }
        Ok(positions)
    }
}
