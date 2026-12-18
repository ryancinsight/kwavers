//! GPU PSTD medium snapshot refuses a bad density before any device work.

use super::super::PstdMediumSnapshot;
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_solver::forward::pstd::config::PowerLawDispersion;

/// `HeterogeneousMedium::density` passes a NaN or zero density through
/// instead of flooring it to 1 kg/m³, so the snapshot, which uploads
/// `1/ρ₀`, must refuse it through the shared reference-speed check (#1865).
/// Capturing the snapshot needs no GPU device.
#[test]
fn snapshot_refuses_nan_and_zero_density() {
    let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(4, 4, 4, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    let capture = |medium: &HeterogeneousMedium| {
        PstdMediumSnapshot::from_medium(&grid, medium, 0.0, 1.5, PowerLawDispersion::Causal)
    };
    assert!(capture(&medium).is_ok());
    for invalid in [f64::NAN, 0.0] {
        medium.density[[1, 2, 3]] = invalid;
        let err = capture(&medium).unwrap_err();
        assert!(err.to_string().contains("density"), "{invalid}: {err}");
    }
}
