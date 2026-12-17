//! Basic source types
//!
//! This module contains fundamental source types that are commonly used
//! in acoustic simulations.

pub mod linear_array;
pub mod matrix_array;
pub mod piston;

pub use linear_array::LinearArray;
pub use matrix_array::MatrixArray;
pub use piston::{PistonApodization, PistonBuilder, PistonConfig, PistonSource};

/// Broadband focusing firing delays \[s\] shared by [`LinearArray`] and
/// [`MatrixArray`]: `τ_i = (max_j d_j − d_i)/c`
/// ([`kwavers_math::geometry::delays::focus_firing_delays`], Szabo 2014, §7.3).
fn focus_time_delays(
    positions: &[(f64, f64, f64)],
    focus: [f64; 3],
    sound_speed: f64,
) -> kwavers_core::error::KwaversResult<Vec<f64>> {
    let delays =
        kwavers_math::geometry::delays::focus_firing_delays(positions, focus, sound_speed)?
            .into_vec();
    log::debug!(
        "Adjusted focus to ({}, {}, {})",
        focus[0],
        focus[1],
        focus[2]
    );
    Ok(delays)
}
