//! Switching-edge losses, delegating to [`electra_board_field::si_emi`].

use aequitas_014::systems::si::quantities::{
    Capacitance, ElectricCharge, ElectricPotential, Frequency,
};

/// Capacitive switching loss (W): `P = f · C · V²`.
#[must_use]
pub fn switching_loss_w(freq_hz: f64, c_f: f64, voltage: f64) -> f64 {
    electra_board_field::si_emi::switching_loss(
        Frequency::from_base(freq_hz),
        Capacitance::from_base(c_f),
        ElectricPotential::from_base(voltage),
    )
    .into_base()
}

/// Gate-drive power (W): `P = Q_g · V_drive · f`.
#[must_use]
pub fn gate_drive_power_w(qg_c: f64, v_drive: f64, freq_hz: f64) -> f64 {
    electra_board_field::si_emi::gate_drive_power(
        ElectricCharge::from_base(qg_c),
        ElectricPotential::from_base(v_drive),
        Frequency::from_base(freq_hz),
    )
    .into_base()
}

/// Reverse-recovery switching loss (W): `P = Q_rr · V · f`.
#[must_use]
pub fn reverse_recovery_loss_w(qrr_c: f64, voltage: f64, freq_hz: f64) -> f64 {
    electra_board_field::si_emi::reverse_recovery_loss(
        ElectricCharge::from_base(qrr_c),
        ElectricPotential::from_base(voltage),
        Frequency::from_base(freq_hz),
    )
    .into_base()
}
