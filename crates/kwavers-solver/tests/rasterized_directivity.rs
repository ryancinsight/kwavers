//! Single-element benchmark for #1962. Drive the actual full-wave source
//! builder and propagate every signed cell with the outgoing homogeneous
//! Helmholtz kernel at finite range. This isolates source discretization from
//! time stepping, PML and numerical dispersion. The oracle uses only physical
//! width and wavelength, independently of the BLI lattice and grid weights.

use kwavers_grid::Grid;
use kwavers_math::{fft::Complex64, j1, sinc};
use kwavers_solver::forward::bem::green::green_helmholtz;
use kwavers_transducer::KWaveArray;
use leto::Array2;
use std::f64::consts::{PI, TAU};

const LAMBDA: f64 = 0.001;
const RANGE: f64 = 200.0 * LAMBDA;

fn pattern_error(disk: bool, widths: f64, ppw: f64) -> f64 {
    // Largest half-width is 16 cells. Leave room for the 7-cell BLI stencil.
    let step = LAMBDA / ppw;
    let grid = Grid::new(49, 49, 17, step, step, step).unwrap();
    let centre = grid.indices_to_coordinates(24, 24, 8);
    let width = widths * LAMBDA;
    let mut array = KWaveArray::new();
    if disk {
        array.add_disc_element(centre, width, None).unwrap();
    } else {
        array.add_rect_element(centre, width, width).unwrap();
    }
    assert_eq!(
        array.first_under_resolved_element(&grid).is_some(),
        widths * ppw < KWaveArray::MIN_PLANAR_CELLS
    );
    let drive = Array2::<f64>::from_shape_fn([1, 1], |_| 1.0);
    let (mask, amplitudes) = array.build_per_element_source(&grid, &drive).unwrap();

    // Source signal rows follow MATLAB active-cell order (x fastest).
    let mut sources = Vec::with_capacity(amplitudes.shape()[0]);
    for k in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                if mask[[i, j, k]] != 0.0 {
                    let (x, y, z) = grid.indices_to_coordinates(i, j, k);
                    let point = [x - centre.0, y - centre.1, z - centre.2];
                    sources.push((point, amplitudes[[sources.len(), 0]]));
                }
            }
        }
    }
    assert_eq!(sources.len(), amplitudes.shape()[0]);
    let pressure = |angle: f64| {
        let receiver = [RANGE * angle.sin(), 0.0, RANGE * angle.cos()];
        let mut total = Complex64::ZERO;
        for &(point, amplitude) in &sources {
            total += green_helmholtz(TAU / LAMBDA, point, receiver).0 * amplitude;
        }
        total.norm()
    };
    let broadside = pressure(0.0);
    assert!(broadside.is_finite() && broadside > 0.0);
    let mut worst = 0.0_f64;
    for degrees in (5..=80).step_by(5) {
        let angle = f64::from(degrees).to_radians();
        let u = PI * widths * angle.sin();
        let oracle = if disk { 2.0 * j1(u) / u } else { sinc(u) };
        let error = (pressure(angle) / broadside - oracle.abs()).abs();
        assert!(error.is_finite());
        worst = worst.max(error);
    }
    worst
}

#[test]
#[allow(clippy::print_stdout)]
fn weighted_source_matches_disk_and_square_pressure_patterns() {
    for disk in [true, false] {
        for widths in [0.5, 1.0, 2.0] {
            for ppw in [4.0, 8.0, 16.0] {
                let error = pattern_error(disk, widths, ppw);
                println!("disk={disk} width_lambda={widths} ppw={ppw} max_abs_error={error:.6}");
                // At a pattern null, relative error is undefined. Use absolute
                // error normalized by the on-axis pressure for every angle.
                let limit = if widths * ppw >= KWaveArray::MIN_PLANAR_CELLS {
                    0.01
                } else {
                    0.04
                };
                assert!(
                    error < limit,
                    "disk={disk} width={widths} ppw={ppw} error={error}"
                );
            }
        }
    }
}
