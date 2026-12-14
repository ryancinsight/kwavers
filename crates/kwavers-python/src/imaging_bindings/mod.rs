mod registration;
mod transcranial_error;
mod transcranial_slice_inversion;
mod transcranial_volume_inversion;
#[allow(
    clippy::too_many_arguments,
    reason = "the triplet-pulse bindings preserve Python positional and keyword signatures"
)]
mod triplet_pulse;

pub use registration::register;
