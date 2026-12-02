//! Sign-preserving wall Mach coefficient for the Gilmore equation.

/// Floor on |(1 − u/C)| in the Gilmore left-hand coefficient, where
/// `C` is the local Tait sound speed at the bubble wall.
///
/// The coefficient (1 − u/C) is singular only at u = +C exactly. It is
/// regularised to this floor (sign preserved) so the acceleration
/// stays defined in a neighbourhood of the singularity instead of the
/// model erroring out: the inertial-collapse trajectories this model
/// exists for pass wall Mach numbers (against the local wall sound
/// speed) beyond the old |u/C| > 0.99 hard error. The floor value
/// 0.01 is the complement of the old 0.99 guard, so every evaluation
/// the old guard admitted is computed with the unmodified coefficient
/// and is bit-identical; only the previously-erroring domain is
/// extended. States with |u| ≳ C are outside the Kirkwood–Bethe
/// derivation regime — they are *flagged* via `state.mach_number`,
/// not errored. (The Keller–Miksis floor is 0.05 against its
/// ambient-c Mach and its old 0.95 guard — same construction,
/// model-local values; see KW-PHYS-009 item 5.)
pub(super) const WALL_MACH_COEFFICIENT_FLOOR: f64 = 0.01;

/// Regularised (1 − u/C): clamped away from zero at
/// [`WALL_MACH_COEFFICIENT_FLOOR`], sign preserved.
pub(super) fn regularised_one_minus_wall_mach(u_c: f64) -> f64 {
    let x = 1.0 - u_c;
    if x.abs() < WALL_MACH_COEFFICIENT_FLOOR {
        if x < 0.0 {
            -WALL_MACH_COEFFICIENT_FLOOR
        } else {
            WALL_MACH_COEFFICIENT_FLOOR
        }
    } else {
        x
    }
}
