//! IPC-2221B Table 6-1 column **B2** (external conductors, uncoated, sea level
//! to 3050 m) minimum conductor spacing (mm) for `voltage_v` between conductors.
//!
//! One column of the table, row for row (#1319): B1 is internal conductors and
//! A6 is external component leads, neither of which applies to bare external
//! traces. Above 500 V the per-volt increment `0.005 mm/V` is added to the
//! 500 V value (Table 6-1 note). The 101–150 V row is **0.60 mm**, the SSOT that
//! [`crate::rules::CreepageRule::holohv`] matches, so the routing creepage
//! rule, the DRU HV-creepage rule, and the `.kicad_dru` emission can never
//! silently drift apart.

/// Upper row voltage (V, DC or AC peak) and B2 spacing (mm), IPC-2221B Table 6-1.
const B2_ROWS: [(f64, f64); 9] = [
    (15.0, 0.1),
    (30.0, 0.1),
    (50.0, 0.6),
    (100.0, 0.6),
    (150.0, 0.6),
    (170.0, 1.25),
    (250.0, 1.25),
    (300.0, 1.25),
    (500.0, 2.5),
];

/// B2 per-volt increment above 500 V (mm/V).
const B2_PER_VOLT_ABOVE_500: f64 = 0.005;

/// IPC-2221B Table 6-1 B2 (external uncoated, below 3050 m) minimum conductor
/// spacing (mm) for `voltage_v` between conductors. Above 500 V it grows at
/// 0.005 mm/V from the 500 V value.
#[must_use]
pub fn ipc2221_min_spacing_mm(voltage_v: f64) -> f64 {
    let v = voltage_v.abs();
    B2_ROWS.iter().find(|&&(upper, _)| v <= upper).map_or_else(
        || 2.5 + (v - 500.0) * B2_PER_VOLT_ABOVE_500,
        |&(_, spacing)| spacing,
    )
}
