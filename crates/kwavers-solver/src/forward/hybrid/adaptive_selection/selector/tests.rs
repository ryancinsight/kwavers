//! Regression tests for #1424: material metrics come from the medium and the
//! field roughness is dimensionless, so quiet and resolved fields in a
//! homogeneous medium select the spectral method.

use super::{AdaptiveMethodSelector, SelectedMethod};
use crate::forward::hybrid::adaptive_selection::{HybridSelectionCriteria, MaterialMetrics};
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use leto::{Array3, Array4};
use std::f64::consts::PI;

const N: usize = 16;
const DX: f64 = 1.0e-4;
const DT: f64 = 2.0e-8;
/// 1.5 mm wavelength on a 0.1 mm grid: 15 points per wavelength.
const WAVELENGTH: f64 = 1.5e-3;

fn grid() -> Grid {
    Grid::new(N, N, N, DX, DX, DX).unwrap()
}

fn plane_wave(amplitude: f64) -> Array4<f64> {
    let mut fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, N, N, N));
    let p_idx = UnifiedFieldType::Pressure.index();
    for i in 0..N {
        let value = amplitude * (2.0 * PI * i as f64 * DX / WAVELENGTH).sin();
        for j in 0..N {
            for k in 0..N {
                fields[[p_idx, i, j, k]] = value;
            }
        }
    }
    fields
}

fn select(fields: &Array4<f64>) -> Array3<SelectedMethod> {
    let grid = grid();
    let medium =
        HomogeneousMedium::from_minimal(DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM, &grid);
    AdaptiveMethodSelector::new(HybridSelectionCriteria::default())
        .select_methods(fields, &medium, &grid, DT)
        .unwrap()
}

#[test]
fn quiet_field_in_homogeneous_water_selects_spectral() {
    // Before #1424: p ≡ 0 was passed as density and sound speed, giving NaN
    // homogeneity, NaN spectral/FD scores and a DG fall-through everywhere.
    let selection = select(&Array4::zeros((UnifiedFieldType::COUNT, N, N, N)));
    assert!(selection.iter().all(|&m| m == SelectedMethod::Spectral));
}

#[test]
fn resolved_plane_wave_selection_is_spectral_and_amplitude_invariant() {
    // Before #1424 the raw |∇p| (≈ 3e3 Pa/m at 1 Pa) drove the spectral score
    // to −917 and picked DG; a dimensionless roughness makes the choice
    // independent of the pressure scale.
    let one_pa = select(&plane_wave(1.0));
    let one_kpa = select(&plane_wave(1.0e3));
    assert!(one_pa.iter().all(|&m| m == SelectedMethod::Spectral));
    assert_eq!(one_pa, one_kpa);
}

#[test]
fn material_metrics_are_finite_for_zero_and_contrasting_properties() {
    let zeros = Array3::<f64>::zeros((3, 3, 3));
    let quiet = MaterialMetrics::compute(zeros.view(), zeros.view(), (1, 1, 1));
    assert_eq!(quiet.homogeneity, 1.0);
    assert_eq!(quiet.interface_proximity, 0.0);

    // Water centre next to a 1.2 kg/m³ air cell: contrast bounded by 1.
    let mut density = Array3::from_elem((3, 3, 3), DENSITY_WATER_NOMINAL);
    density[[2, 1, 1]] = 1.2;
    let speed = Array3::from_elem((3, 3, 3), SOUND_SPEED_WATER_SIM);
    let interface = MaterialMetrics::compute(density.view(), speed.view(), (1, 1, 1));
    assert!((0.0..=1.0).contains(&interface.homogeneity));
    assert!((0.0..=1.0).contains(&interface.interface_proximity));
    assert!(interface.interface_proximity > 0.99);
}
