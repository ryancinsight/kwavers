//! Synchronous external tracking for independent flexible array elements.

use super::{CalibrationManager, KalmanState};
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use leto::Array2;
use tyche_core::uncertainty::kalman::{AxisCovariance, KalmanError, Motion};

/// Discrete acceleration variance in m²/s⁴ (#1356).
const ACCEL_VARIANCE: f64 = 0.01;

fn numerical(error: KalmanError) -> KwaversError {
    KwaversError::Numerical(NumericalError::SolverFailed {
        method: "Constant velocity tracking".to_owned(),
        reason: format!("{error:?}"),
    })
}

impl CalibrationManager {
    pub(super) fn kalman_filter_update(
        &mut self,
        measurements: &Array2<f64>,
        sigma: f64,
        timestamp: f64,
        output: &mut Array2<f64>,
    ) -> KwaversResult<()> {
        let [count, axes] = measurements.shape();
        if count == 0
            || axes != 3
            || self
                .kalman_state
                .as_ref()
                .is_some_and(|s| s.tracks.len() != count)
        {
            return Err(KwaversError::Shape(
                "expected a fixed nonempty N × 3 tracking frame".to_owned(),
            ));
        }
        let variance = sigma * sigma;
        if sigma < 0.0 || !variance.is_finite() || (sigma > 0.0 && variance == 0.0) {
            return Err(KwaversError::InvalidInput(
                "invalid tracking standard deviation".to_owned(),
            ));
        }
        let dt = timestamp - self.last_calibration_time;
        let at_origin = self.kalman_state.is_none() && timestamp == 0.0;
        if !dt.is_finite() || (dt <= 0.0 && !at_origin) {
            return Err(KwaversError::InvalidInput(
                "tracking time must advance".to_owned(),
            ));
        }
        // P₀ = I, F and Q repeat the same 2×2 block on every axis.
        // H selects positions and R = σ²I. Means differ, gains do not.
        let mut initial = None;
        let state = if let Some(previous) = &mut self.kalman_state {
            previous
        } else {
            let zero = Motion {
                position: [0.0; 3],
                velocity: [0.0; 3],
            };
            initial.insert(KalmanState {
                tracks: vec![zero; count],
                spare: vec![zero; count],
                covariance: AxisCovariance::new([[1.0, 0.0], [0.0, 1.0]]).map_err(numerical)?,
            })
        };
        let correction = if at_origin {
            state.covariance.observe(variance)
        } else {
            state.covariance.step(dt, ACCEL_VARIANCE, variance)
        }
        .map_err(numerical)?;

        for (row, (&prior, next)) in state.tracks.iter().zip(&mut state.spare).enumerate() {
            let observation = core::array::from_fn(|axis| measurements[[row, axis]]);
            if !observation.iter().all(|x| x.is_finite()) {
                return Err(KwaversError::InvalidInput(
                    "non-finite tracking observation".to_owned(),
                ));
            }
            *next = correction.apply(prior, observation).map_err(numerical)?;
        }
        // The output may already contain the active geometry. Complete all
        // fallible work before writing even the first position.
        for (row, next) in state.spare.iter().enumerate() {
            for (axis, value) in next.position.into_iter().enumerate() {
                output[[row, axis]] = value;
            }
        }
        state.covariance = correction.posterior();
        core::mem::swap(&mut state.tracks, &mut state.spare);
        if initial.is_some() {
            self.kalman_state = initial;
        }
        Ok(())
    }
}
