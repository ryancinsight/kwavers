//! Per-element and spectral-shape kernels for the residual-gas operator.

use crate::forward::lanes::for_each_z_lane;
use crate::multiphysics::residual_gas_coupling::BubblyMediumProps;
use kwavers_physics::acoustics::bubble_dynamics::{
    commander_prosperetti_attenuation, commander_prosperetti_phase_velocity,
};
use leto::Array3;

/// Reference void fraction used to evaluate the (Î²-independent) spectral *shape*
/// ratio. It cancels in `Î±_cp(Ï‰)/Î±_cp(Ï‰_drive)`, so any dilute value works.
pub(crate) const SHAPE_REFERENCE_VOID_FRACTION: f64 = 1.0e-4;

pub(crate) fn multiply_spectral_shape(
    spectrum: &mut Array3<kwavers_math::fft::Complex64>,
    shape: &Array3<f64>,
) {
    assert_eq!(
        spectrum.shape(),
        shape.shape(),
        "invariant: residual-gas spectral field shape matches spectral shape"
    );

    if let (Some(spectrum_values), Some(shape_values)) = (spectrum.as_slice_mut(), shape.as_slice())
    {
        let [_nx, ny, nz] = shape.shape();
        let element_bytes = size_of::<kwavers_math::fft::Complex64>() + size_of::<f64>();
        for_each_z_lane(
            spectrum_values,
            [ny, nz],
            element_bytes,
            |start, _, _, lane| {
                for (spectrum, &factor) in lane.iter_mut().zip(&shape_values[start..start + nz]) {
                    *spectrum *= factor;
                }
            },
        );
        return;
    }

    let [nx, ny, nz] = spectrum.shape();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                spectrum[[i, j, k]] *= shape[[i, j, k]];
            }
        }
    }
}

/// Per-element residual-gas loss update `field -= dt Â· câ‚€ Â· m(x) Â· loss`,
/// applied to a state variable (split density or velocity) whose spectrally
/// shaped copy is `loss = IFFT(Ä(|k|)Â·FFT(field))`.
pub(crate) fn apply_residual_gas_loss(
    field: &mut Array3<f64>,
    c0: &Array3<f64>,
    magnitude: &Array3<f64>,
    loss: &Array3<f64>,
    dt: f64,
) {
    assert_eq!(
        field.shape(),
        c0.shape(),
        "invariant: residual-gas field shape matches sound speed"
    );
    assert_eq!(
        field.shape(),
        magnitude.shape(),
        "invariant: residual-gas field shape matches loss magnitude"
    );
    assert_eq!(
        field.shape(),
        loss.shape(),
        "invariant: residual-gas field shape matches loss field"
    );

    if let (Some(field_values), Some(c0_values), Some(magnitude_values), Some(loss_values)) = (
        field.as_slice_mut(),
        c0.as_slice(),
        magnitude.as_slice(),
        loss.as_slice(),
    ) {
        let [_nx, ny, nz] = c0.shape();
        for_each_z_lane(
            field_values,
            [ny, nz],
            4 * size_of::<f64>(),
            |start, _, _, lane| {
                let end = start + nz;
                let inputs = c0_values[start..end]
                    .iter()
                    .zip(&magnitude_values[start..end])
                    .zip(&loss_values[start..end]);
                for (field, ((&c0, &magnitude), &loss)) in lane.iter_mut().zip(inputs) {
                    *field -= dt * c0 * magnitude * loss;
                }
            },
        );
        return;
    }

    let shape = field.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                field[[i, j, k]] -= dt * c0[[i, j, k]] * magnitude[[i, j, k]] * loss[[i, j, k]];
            }
        }
    }
}

pub(crate) fn apply_residual_gas_dispersion(
    pressure: &mut Array3<f64>,
    c0: &Array3<f64>,
    scale: &Array3<f64>,
    dispersion: &Array3<f64>,
) {
    assert_eq!(
        pressure.shape(),
        c0.shape(),
        "invariant: residual-gas pressure shape matches sound speed"
    );
    assert_eq!(
        pressure.shape(),
        scale.shape(),
        "invariant: residual-gas pressure shape matches dispersion scale"
    );
    assert_eq!(
        pressure.shape(),
        dispersion.shape(),
        "invariant: residual-gas pressure shape matches dispersion field"
    );

    if let (Some(pressure_values), Some(c0_values), Some(scale_values), Some(dispersion_values)) = (
        pressure.as_slice_mut(),
        c0.as_slice(),
        scale.as_slice(),
        dispersion.as_slice(),
    ) {
        let [_nx, ny, nz] = c0.shape();
        for_each_z_lane(
            pressure_values,
            [ny, nz],
            4 * size_of::<f64>(),
            |start, _, _, lane| {
                let end = start + nz;
                let inputs = c0_values[start..end]
                    .iter()
                    .zip(&scale_values[start..end])
                    .zip(&dispersion_values[start..end]);
                for (pressure, ((&c0, &scale), &dispersion)) in lane.iter_mut().zip(inputs) {
                    *pressure += c0 * c0 * scale * dispersion;
                }
            },
        );
        return;
    }

    let shape = pressure.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let c0 = c0[[i, j, k]];
                pressure[[i, j, k]] += c0 * c0 * scale[[i, j, k]] * dispersion[[i, j, k]];
            }
        }
    }
}

/// True broadband bubble-cloud attenuation spectral shape `Ä(f)` at the
/// representative radius: the Commanderâ€“Prosperetti attenuation at frequency
/// `freq_hz` normalised by its value at the drive frequency.
///
/// Returns `0.0` for non-positive frequencies (the DC bin carries no
/// attenuation). This is the genuine resonant spectrum â€” it peaks near the
/// Minnaert resonance and is **not** a power law of frequency.
#[must_use]
pub fn cp_spectral_shape(
    freq_hz: f64,
    drive_freq_hz: f64,
    c_liquid: f64,
    rho_liquid: f64,
    props: &BubblyMediumProps,
) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return 0.0;
    }
    let alpha = |f: f64| {
        commander_prosperetti_attenuation(
            f,
            SHAPE_REFERENCE_VOID_FRACTION,
            props.bubble_radius,
            c_liquid,
            rho_liquid,
            props.mu_liquid,
            props.p0,
            props.polytropic,
        )
    };
    let denom = alpha(drive_freq_hz);
    if denom > 0.0 {
        alpha(freq_hz) / denom
    } else {
        0.0
    }
}

/// Dimensionless bubble-cloud dispersion stiffness deviation at the reference
/// void fraction: `Ä¥(f) = (c_p(f)Â² âˆ’ c_liquidÂ²)/c_liquidÂ²`, evaluated at
/// `SHAPE_REFERENCE_VOID_FRACTION`. Negative below resonance (slowdown, the
/// Wood regime at low `f`), positive above resonance (anomalous dispersion).
/// Returns `0.0` for non-positive frequencies (the DC bin carries no dispersion).
#[must_use]
pub fn cp_dispersion_stiffness(
    freq_hz: f64,
    c_liquid: f64,
    rho_liquid: f64,
    props: &BubblyMediumProps,
) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 || c_liquid <= 0.0 || c_liquid.is_nan() {
        return 0.0;
    }
    let cp = commander_prosperetti_phase_velocity(
        freq_hz,
        SHAPE_REFERENCE_VOID_FRACTION,
        props.bubble_radius,
        c_liquid,
        rho_liquid,
        props.mu_liquid,
        props.p0,
        props.polytropic,
    );
    (cp * cp - c_liquid * c_liquid) / (c_liquid * c_liquid)
}
