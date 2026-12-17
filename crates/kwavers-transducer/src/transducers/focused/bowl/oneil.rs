//! O'Neil's closed-form on-axis field of a spherically focused bowl.

use super::BowlTransducer;
use aequitas::systems::si::quantities::{Length, Time};
use aequitas::systems::si::units::{Hertz, Meter, Pascal, Radian, Second};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::constants::SOUND_SPEED_WATER;

impl BowlTransducer {
    /// On-axis pressure from O'Neil's (1949) closed form.
    ///
    /// With `z` the axial distance from the bowl apex (`config.center`), `R`
    /// the radius of curvature, `a` the aperture radius and
    /// `h = R − √(R² − a²)` the cap height, the on-axis amplitude is
    ///
    /// ```text
    /// |p(z)| = 2 p0 |sin(k (√((z − h)² + a²) − z) / 2)| / |1 − z/R|
    /// ```
    ///
    /// which tends to the focal gain `p0 k h` at `z = R` (O'Neil 1949; the same
    /// expression as k-Wave's `focusedBowlONeil.m`). Using
    /// `a² + h² = 2 R h`, the phase difference is evaluated as
    /// `√((z − h)² + a²) − z = 2 h (R − z) / (√((z − h)² + a²) + z)`, so the
    /// quotient is a finite `sinc` with no cancellation at the focus.
    ///
    /// The returned value is `|p(z)| sin(ωt − k z + φ)`.
    ///
    /// Reference: O'Neil, H. T. (1949). "Theory of focusing radiators."
    /// J. Acoust. Soc. Am. 21(5), 516–526.
    #[must_use]
    pub fn oneil_solution(&self, z: Length<f64>, time: Time<f64>) -> f64 {
        let r = self.config.radius_of_curvature.in_unit::<Meter>();
        let a = self.config.diameter.in_unit::<Meter>() / 2.0;
        let frequency_hz = self.config.frequency.in_unit::<Hertz>();
        let k = TWO_PI * frequency_hz / SOUND_SPEED_WATER;
        let omega = TWO_PI * frequency_hz;
        let z_m = z.in_unit::<Meter>();

        // Cap height without cancellation for shallow bowls.
        let h = a * a / (r + r.mul_add(r, -(a * a)).sqrt());
        let rim_distance = (z_m - h).hypot(a);
        // k (rim_distance − z) / 2 = x (R − z), with x = k h / (rim_distance + z).
        let x = k * h / (rim_distance + z_m);
        let axial_offset = r - z_m;
        // 2 |sin(x (R − z))| / |(R − z)/R| = 2 R x |sinc(x (R − z))|.
        let argument = x * axial_offset;
        let sinc = if argument.abs() < f64::EPSILON {
            1.0
        } else {
            argument.sin() / argument
        };
        let p_amplitude = self.config.amplitude.in_unit::<Pascal>() * 2.0 * r * x * sinc.abs();

        p_amplitude
            * (omega * time.in_unit::<Second>() - k * z_m + self.config.phase.in_unit::<Radian>())
                .sin()
    }
}
