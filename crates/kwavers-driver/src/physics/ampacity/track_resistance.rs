use super::ipc2221::{copper_thickness_m, COPPER_RESISTIVITY_OHM_M};

/// DC resistance (Ω) of a copper track of length/width (metres) and weight (oz).
#[must_use]
pub fn track_resistance(len_m: f64, width_m: f64, copper_oz: f64) -> f64 {
    let t = copper_thickness_m(copper_oz);
    if width_m <= 0.0 || t <= 0.0 {
        return 0.0;
    }
    COPPER_RESISTIVITY_OHM_M * len_m / (width_m * t)
}
