//! Bounded bracketing and bisection on a smooth feasible ray (Nocedal
//! and Wright, Algorithms 3.5–3.6). The first clipping point bounds the
//! interval. A projected chord is not the derivative at a kink.

use super::{write_trial_model, AcceptedStep, SearchStart, ARMIJO_C1};
use crate::inverse::fwi::time_domain::constraints::{MAX_VELOCITY, MIN_VELOCITY};
use crate::inverse::fwi::time_domain::inversion::Iteration;
use crate::inverse::reconstruction::seismic::constants::WOLFE_CONSTANT;
use kwavers_core::error::KwaversResult;
use leto::Array3;

pub(in crate::inverse::fwi::time_domain) fn strong_wolfe(
    start: &SearchStart<'_>,
    direction: &Array3<f64>,
    initial_step: f64,
    trials: usize,
    mut evaluate: impl FnMut(&Array3<f64>) -> KwaversResult<Option<Iteration>>,
) -> KwaversResult<Option<(AcceptedStep, Iteration)>> {
    let derivative = |g: &Array3<f64>| {
        -g.iter()
            .zip(direction.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
    };
    let slope = derivative(start.gradient);
    if !slope.is_finite() || slope >= 0.0 {
        return Ok(None);
    }

    let mut trial = Array3::zeros(start.model.shape());
    let mut step = initial_step;
    let mut lower = 0.0;
    let mut upper: Option<f64> = None;
    let mut best = start.objective;
    for _ in 0..trials {
        if !(step > lower && step.is_finite()) || upper.is_some_and(|hi| step >= hi) {
            break;
        }
        write_trial_model(&mut trial, start.model, direction, -step);
        let feasible = trial.iter().zip(direction.iter()).all(|(&x, &p)| {
            (x > MIN_VELOCITY && x < MAX_VELOCITY)
                || (p == 0.0 && (MIN_VELOCITY..=MAX_VELOCITY).contains(&x))
        });
        let pass = if feasible { evaluate(&trial)? } else { None };
        if let Some(next) = pass {
            let value = next.objective;
            let d = derivative(&next.gradient);
            if value.is_finite()
                && value < best
                && value <= ARMIJO_C1.mul_add(step * slope, start.objective)
                && d.is_finite()
            {
                if d.abs() <= -WOLFE_CONSTANT * slope {
                    return Ok(Some((
                        AcceptedStep {
                            model: trial,
                            objective: value,
                            step,
                        },
                        next,
                    )));
                }
                if d < 0.0 {
                    lower = step;
                    best = value;
                    step = upper.map_or(2.0 * step, |hi| lower + 0.5 * (hi - lower));
                    continue;
                }
            }
        }
        upper = Some(step);
        step = lower + 0.5 * (step - lower);
    }
    Ok(None)
}
