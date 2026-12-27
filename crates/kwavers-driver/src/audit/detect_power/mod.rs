//! Power-integrity and acoustic-pulser domain audit detectors.

pub mod decoupling;
pub mod plane;
pub mod via;

pub(crate) use plane::{
    detect_charge_recycling_violations_board, detect_charge_recycling_with_names,
    detect_pulse_skip_violations, detect_pulse_skip_with_params,
};
