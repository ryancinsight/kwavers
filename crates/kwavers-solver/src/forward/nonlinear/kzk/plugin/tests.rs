//! KZK plugin adapter tests.

use super::*;
use crate::plugin::test_support::{make_context, null_plugin_fields, NullBoundary};
use crate::plugin::Plugin;
use kwavers_core::constants::{DENSITY_WATER, SOUND_SPEED_WATER};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use leto::Array4;

fn small_grid() -> Grid {
    // Axial-elongated: grid.nx (therapy axial) > grid.ny so the KZK
    // parabolic angle check (atan(KZK_nx·dx / (2·KZK_nz·dz))) passes.
    // KZK_nx = grid.ny = 16, KZK_nz = grid.nx = 32 → atan(16/64) ≈ 14°.
    Grid::new(32, 16, 16, 1e-3, 1e-3, 1e-3).expect("grid")
}

fn water(grid: &Grid) -> HomogeneousMedium {
    HomogeneousMedium::new(DENSITY_WATER, SOUND_SPEED_WATER, 0.0, 0.0, grid)
}

/// Plane-wave absorption oracle: lossless medium preserves finite,
/// positive amplitude through the propagation.
#[test]
fn plane_wave_absorption_oracle() {
    let grid = small_grid();
    let mut medium = water(&grid);
    medium
        .set_acoustic_properties(0.0, 1.0, 5.0)
        .expect("set_acoustic_properties");

    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    // Uniform plane wave of 1 Pa.
    let mut fields = Array4::<f64>::zeros((1, grid.nx, grid.ny, grid.nz));
    for ix in 0..grid.nx {
        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                fields[[0, ix, iy, iz]] = 1.0;
            }
        }
    }

    let extra = null_plugin_fields(&grid);
    let mut boundary = NullBoundary;
    let mut ctx = make_context(&extra, &mut boundary);
    let dt = 1.0e-7;

    // First update triggers full propagation and writes the first slice.
    plugin
        .update(&mut fields, &grid, &medium, dt, 0.0, &mut ctx)
        .expect("update");

    // The initial slice must be finite and positive.
    let p000 = fields[[0, 0, 0, 0]];
    assert!(
        p000.is_finite() && p000 > 0.0,
        "lossless plane-wave: p(0,0,0) must be finite positive, got {p000}"
    );
}

/// Plugin must evolve the field: a centred pulse in lossless water
/// changes after update steps.
#[test]
fn plugin_evolves_real_field() {
    let grid = small_grid();
    let medium = water(&grid);
    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    let mut fields = Array4::<f64>::zeros((1, grid.nx, grid.ny, grid.nz));
    fields[[0, 8, 8, 8]] = 1.0e5;
    let before = fields.clone();

    let extra = null_plugin_fields(&grid);
    let mut boundary = NullBoundary;
    let mut ctx = make_context(&extra, &mut boundary);
    let dt = 5.0e-8;

    for step in 0..5 {
        plugin
            .update(&mut fields, &grid, &medium, dt, step as f64 * dt, &mut ctx)
            .expect("update");
    }

    assert!(
        fields.iter().all(|v| v.is_finite()),
        "field must remain finite (stable step)"
    );
    let max_change = fields
        .iter()
        .zip(before.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_change > 0.0,
        "plugin must evolve the field (real computation); max change = {max_change} Pa"
    );
}

/// Focused beam: Gaussian source propagates and produces non-zero
/// on-axis amplitude at the midpoint.
#[test]
fn focused_beam_amplitude() {
    let grid = Grid::new(32, 16, 16, 0.5e-3, 0.5e-3, 0.5e-3).expect("grid");
    let medium = water(&grid);
    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    let mut fields = Array4::<f64>::zeros((1, grid.nx, grid.ny, grid.nz));
    // Gaussian source centred on the transverse plane (iy, iz).
    let cy = grid.ny as f64 / 2.0;
    let cz = grid.nz as f64 / 2.0;
    let sigma = grid.ny as f64 / 4.0;
    for ix in 0..grid.nx {
        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                let r2 = ((iy as f64 - cy).powi(2) + (iz as f64 - cz).powi(2)) / (sigma * sigma);
                fields[[0, ix, iy, iz]] = (-r2).exp();
            }
        }
    }

    let extra = null_plugin_fields(&grid);
    let mut boundary = NullBoundary;
    let mut ctx = make_context(&extra, &mut boundary);
    let dt = 5.0e-8;

    // Run through all z-slices (grid.nx = therapy axial = KZK nz).
    for step in 0..grid.nx {
        plugin
            .update(&mut fields, &grid, &medium, dt, step as f64 * dt, &mut ctx)
            .expect("update");
    }

    // All written values must be finite.
    assert!(
        fields.iter().all(|v| v.is_finite()),
        "focused beam: field must remain finite"
    );

    // The on-axis centre point should have non-zero amplitude.
    let mid_y = grid.ny / 2;
    let mid_z = grid.nz / 2;
    let mid_x = grid.nx / 2;
    let p_centre = fields[[0, mid_x, mid_y, mid_z]];
    assert!(
        p_centre.abs() > 0.0,
        "focused beam: on-axis pressure must be non-zero, got {p_centre}"
    );
}
