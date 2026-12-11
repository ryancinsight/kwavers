//! Integration of the stored potential energy in a linear pressure field.

use aequitas::systems::si::quantities::{Energy, MassDensity, Pressure, Velocity};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::Array3;

use super::energy_arithmetic::{potential_energy, BinaryFactor, PositiveEnergySum};

/// Integrate the pressure-only acoustic potential energy on a Cartesian grid.
///
/// Each sample contributes p²ΔV/(2ρc²) using the corresponding local material
/// values. The sum is compensated and keeps a wider intermediate exponent range.
/// The result is in joules. It is not optical deposited energy, acoustic
/// power, or total wave energy when particle velocity is nonzero.
///
/// # Errors
///
/// Rejects shape or grid-spacing mismatches, nonfinite pressure, nonpositive
/// or nonfinite material values, and positive total energy that overflows or
/// rounds to zero in binary64. An exact subnormal rounding boundary with
/// discarded corrections of conflicting signs is also refused rather than
/// guessing which side of the midpoint the result lies on.
pub fn integrate_acoustic_potential_energy(
    grid: &Grid,
    pressure: Pressure<&Array3<f64>>,
    density: MassDensity<&Array3<f64>>,
    sound_speed: Velocity<&Array3<f64>>,
) -> KwaversResult<Energy> {
    let pressure = pressure.into_base();
    let density = density.into_base();
    let sound_speed = sound_speed.into_base();
    let shape = [grid.nx, grid.ny, grid.nz];
    if shape.contains(&0)
        || [pressure.shape(), density.shape(), sound_speed.shape()]
            .iter()
            .any(|field_shape| *field_shape != shape)
    {
        return Err(KwaversError::InvalidInput(
            "pressure, density and sound speed must match the nonempty grid shape".into(),
        ));
    }

    // Decompose the authoritative grid spacings before multiplying them.
    // Even a cell volume outside f64 range can yield representable energy.
    let mut volume = BinaryFactor {
        significand: 1.0,
        exponent: 0,
    };
    for spacing in grid.spacing_typed() {
        let part = positive_factor(spacing.into_base()).ok_or_else(|| {
            KwaversError::InvalidInput("the grid must have positive finite spacing".into())
        })?;
        volume.significand *= part.significand;
        volume.exponent += part.exponent;
    }

    // Leto iterates in logical order even for independently arranged fields.
    let mut total = PositiveEnergySum::default();
    for ((&p, &rho), &c) in pressure.iter().zip(density.iter()).zip(sound_speed.iter()) {
        let (Some(rho), Some(c), true) = (positive_factor(rho), positive_factor(c), p.is_finite())
        else {
            return Err(KwaversError::InvalidInput(
                "energy requires finite pressure, positive finite density and sound speed".into(),
            ));
        };
        if let Some(pressure) = BinaryFactor::new(p.abs()) {
            total.add(BinaryFactor {
                significand: potential_energy(
                    pressure.significand,
                    rho.significand,
                    c.significand,
                    volume.significand,
                ),
                exponent: 2 * (pressure.exponent - c.exponent) + volume.exponent - rho.exponent,
            });
        }
    }

    total.finish().map(Energy::from_base).ok_or_else(|| {
        KwaversError::InvalidInput(
            "total acoustic energy is outside the representable range".into(),
        )
    })
}

fn positive_factor(value: f64) -> Option<BinaryFactor> {
    if value > 0.0 {
        BinaryFactor::new(value)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eunomia::FloatElement;

    fn trace<A, B>(arrange: impl FnOnce() -> A, act: impl FnOnce(A) -> B, check: impl FnOnce(B)) {
        let _trace = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_test_writer()
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
                .finish(),
        );
        let inputs = tracing::info_span!("arrange").in_scope(arrange);
        let results = tracing::info_span!("act").in_scope(|| act(inputs));
        tracing::info_span!("assert").in_scope(|| check(results));
    }

    #[test]
    fn pairs_logical_cells_and_checks_finite_materials() {
        trace(
            || {
                let grid = Grid::new(2, 2, 2, 1.0, 2.0, 3.0).unwrap();
                let p =
                    Array3::from_shape_fn([2, 2, 2], |[x, _, _]| if x == 0 { -2.0 } else { 4.0 });
                let layout = leto::Layout::f_contiguous([2, 2, 2]).unwrap();
                let mut index = 0;
                let rho = leto::Array::new(
                    layout,
                    leto::VecStorage::generate(8, || {
                        index += 1;
                        if index % 2 == 1 {
                            2.0
                        } else {
                            8.0
                        }
                    }),
                )
                .unwrap();
                (grid, p, rho, Array3::from_elem([2, 2, 2], 2.0))
            },
            |(grid, p, rho, c)| {
                let eval = |density, speed| {
                    integrate_acoustic_potential_energy(
                        &grid,
                        Pressure::from_base(&p),
                        MassDensity::from_base(density),
                        Velocity::from_base(speed),
                    )
                };
                let results = [
                    eval(&rho, &c),
                    eval(&rho, &Array3::from_elem([4, 2, 1], 2.0)),
                    eval(&Array3::from_elem([2, 2, 2], 0.0), &c),
                    eval(&rho, &Array3::from_elem([2, 2, 2], f64::INFINITY)),
                ];
                (rho, results)
            },
            |(rho, [observed, wrong_shape, no_density, infinite_speed])| {
                assert_eq!(
                    rho.as_slice_memory_order().unwrap(),
                    &[2., 8., 2., 8., 2., 8., 2., 8.]
                );
                assert!((observed.unwrap().into_base() - 12.0).abs() <= 1e-12);
                assert!(
                    matches!(wrong_shape, Err(KwaversError::InvalidInput(msg)) if msg.contains("grid shape"))
                );
                for invalid in [no_density, infinite_speed] {
                    assert!(
                        matches!(invalid, Err(KwaversError::InvalidInput(msg)) if msg.contains("positive finite density and sound speed"))
                    );
                }
            },
        );
    }

    fn power(exponent: i32) -> f64 {
        1.0_f64.scale_binary(exponent)
    }

    fn field_energy(
        p: &[f64],
        rho: &[f64],
        c: &[f64],
        [dx, dy, dz]: [f64; 3],
    ) -> KwaversResult<f64> {
        let shape = [p.len(), 1, 1];
        let grid = Grid::new(p.len(), 1, 1, dx, dy, dz).unwrap();
        let field = |values: &[f64]| Array3::from_shape_vec(shape, values.to_vec()).unwrap();
        integrate_acoustic_potential_energy(
            &grid,
            Pressure::from_base(&field(p)),
            MassDensity::from_base(&field(rho)),
            Velocity::from_base(&field(c)),
        )
        .map(Energy::into_base)
    }

    #[test]
    fn keeps_finite_cell_energy_across_unrepresentable_intermediates() {
        trace(
            || {
                let (low, high) = (power(-600), power(600));
                [
                    (low, low, [1.0; 3], 0.5),
                    (high, high, [1.0; 3], 0.5),
                    (low, 1.0, [power(400), power(300), power(300)], power(-201)),
                    (low, 1.0, [power(400); 3], 0.5),
                    (high, 1.0, [power(-600); 3], power(-601)),
                    (0.0, 1.0, [power(400); 3], 0.0),
                ]
            },
            |cases| {
                cases.map(|(p, c, spacing, expected)| {
                    (field_energy(&[p], &[1.0], &[c], spacing), expected)
                })
            },
            |results| {
                for (actual, expected) in results {
                    assert_eq!(actual.unwrap().to_bits(), expected.to_bits());
                }
            },
        );
    }

    #[test]
    fn combines_small_terms_before_narrowing_to_the_result_range() {
        trace(
            || (power(-537), power(28)),
            |(low, large)| {
                (
                    field_energy(&[low; 2], &[1.0; 2], &[1.0; 2], [1.0; 3]),
                    [
                        ([large, 1., 1.], [4., 0.5, 0.5]),
                        ([1., 1., large], [0.5, 0.5, 4.]),
                    ]
                    .map(|(p, rho)| field_energy(&p, &rho, &[1.0; 3], [1.0; 3])),
                    [low, power(600)].map(|p| field_energy(&[p], &[1.0], &[1.0], [1.0; 3])),
                )
            },
            |(subnormal, large, invalid)| {
                assert_eq!(subnormal.unwrap().to_bits(), 1);
                for sum in large {
                    assert_eq!(sum.unwrap(), power(53) + 2.0);
                }
                for value in invalid {
                    assert!(
                        matches!(value, Err(KwaversError::InvalidInput(msg)) if msg.contains("outside the representable range"))
                    );
                }
            },
        );
    }

    #[test]
    fn positive_residual_breaks_subnormal_ties_before_final_rounding() {
        trace(
            || (power(-537), power(-600), f64::from_bits(1)),
            |(half, tiny, far)| {
                // Each mixed pair is strictly above 2^-1075 J, even for
                // omitted far-scale bits. 3 half-quanta ties to even 2.
                let mixed = [[half, tiny], [tiny, half], [half, far], [far, half]]
                    .map(|p| field_energy(&p, &[1.0; 2], &[1.0; 2], [1.0; 3]));
                (
                    mixed,
                    field_energy(&[half; 3], &[1.0; 3], &[1.0; 3], [1.0; 3]),
                )
            },
            |(mixed, even)| {
                for value in mixed {
                    assert_eq!(
                        value.expect("positive total rounds above zero").to_bits(),
                        1
                    );
                }
                assert_eq!(even.unwrap().to_bits(), 2);
            },
        );
    }
}
