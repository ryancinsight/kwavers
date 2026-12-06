//! Transactional calculation of typed element delays in the existing array frame.

use super::types::Array2dElement;
use aequitas::systems::si::quantities::{Angle, Length, Time, Velocity};
use aequitas::systems::si::units::{Meter, MeterPerSecond, Radian, Second};

pub(super) fn calculate_delays(
    elements: &[Array2dElement],
    center: [Length<f64>; 3],
    speed: Velocity<f64>,
    focus: Option<Length<f64>>,
    steering: Angle<f64>,
) -> Result<Vec<Time<f64>>, String> {
    let c = speed.in_unit::<MeterPerSecond>();
    let (sin, cos) = steering.in_unit::<Radian>().sin_cos();
    let reference = elements[elements.len() / 2].position[0];
    let invalid = || "Array geometry produces unrepresentable focal or steering delays".to_owned();
    // Always validate the plane-wave law, including while focused, so clearing
    // the focus cannot introduce an invalid state.
    let mut delays = Vec::with_capacity(elements.len());
    for element in elements {
        if element
            .position
            .iter()
            .any(|p| !p.in_unit::<Meter>().is_finite())
        {
            return Err(invalid());
        }
        let offset = (element.position[0] - reference).in_unit::<Meter>();
        let time = offset * sin / c;
        if !time.is_finite() {
            return Err(invalid());
        }
        delays.push(Time::from_unit::<Second>(time));
    }
    let Some(focus) = focus else {
        return Ok(delays);
    };

    let distance = focus.in_unit::<Meter>();
    let focus_x = distance * sin;
    let focus_z = distance * cos;
    let mut latest = f64::NEG_INFINITY;
    for (element, delay) in elements.iter().zip(&mut delays) {
        let [x, y, z] = std::array::from_fn(|axis| {
            (element.position[axis] - center[axis]).in_unit::<Meter>()
        });
        let path = (x - focus_x).hypot(y).hypot(z - focus_z);
        // Preserve the rationalized far-focus law. Nonrepresentable absolute
        // paths must fail rather than enter inf/inf arithmetic.
        if !path.is_finite() {
            return Err(invalid());
        }
        let scale = path.max(distance);
        let denom = path / scale + distance / scale;
        let projected_x = ((-2.0_f64).mul_add(focus_x / scale, x / scale)) / denom;
        let projected_y = (y / scale) / denom;
        let projected_z = ((-2.0_f64).mul_add(focus_z / scale, z / scale)) / denom;
        let excess = x.mul_add(projected_x, y.mul_add(projected_y, z * projected_z)) / c;
        if !excess.is_finite() {
            return Err(invalid());
        }
        *delay = Time::from_unit::<Second>(excess);
        latest = latest.max(excess);
    }
    let latest = Time::from_unit::<Second>(latest);
    for delay in &mut delays {
        *delay = latest - *delay;
        if !delay.in_unit::<Second>().is_finite() {
            return Err(invalid());
        }
    }
    Ok(delays)
}
