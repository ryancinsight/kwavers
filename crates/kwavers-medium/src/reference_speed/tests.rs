use super::reference_sound_speed;
use crate::heterogeneous::HeterogeneousMedium;
use crate::HomogeneousMedium;
use aequitas::systems::si::quantities::{Dimensionless, MassDensity, ReciprocalLength, Velocity};
use kwavers_grid::Grid;

#[test]
fn heterogeneous_reference_is_the_sampled_maximum() {
    let grid = Grid::new(4, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(4, 3, 2, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    medium.sound_speed[[3, 2, 1]] = 2800.0;
    assert_eq!(reference_sound_speed(&medium, &grid).unwrap(), 2800.0);
}

#[test]
fn homogeneous_reference_is_its_speed() {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1482.3, 0.0, 0.0, &grid);
    assert_eq!(reference_sound_speed(&medium, &grid).unwrap(), 1482.3);
}

#[test]
fn heterogeneous_reference_rejects_invalid_raw_cells() {
    use crate::CoreMedium;

    let grid = Grid::new(4, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(4, 3, 2, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, -1.0] {
        medium.sound_speed[[1, 1, 1]] = invalid;
        assert!(reference_sound_speed(&medium, &grid).is_err());
        assert!(medium.max_sound_speed().into_base().is_nan());
    }
}

#[test]
fn heterogeneous_positive_floor_matches_sampled_speed() {
    use crate::{core::MIN_PHYSICAL_SOUND_SPEED, CoreMedium, MaterialFields};

    let grid = Grid::new(4, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(4, 3, 2, false);
    medium.sound_speed.fill(0.5 * MIN_PHYSICAL_SOUND_SPEED);
    medium.density.fill(1000.0);
    let sampled = MaterialFields::sample(&medium, &grid);
    assert_eq!(
        reference_sound_speed(&medium, &grid).unwrap(),
        MIN_PHYSICAL_SOUND_SPEED
    );
    assert_eq!(
        medium.max_sound_speed().into_base(),
        MIN_PHYSICAL_SOUND_SPEED
    );
    assert!(sampled.c0.iter().all(|&c| c == MIN_PHYSICAL_SOUND_SPEED));
}

#[test]
fn heterogeneous_reference_refuses_mismatched_grid_and_speed_shape() {
    let grid = Grid::new(4, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(4, 3, 2, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    let larger = Grid::new(5, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    assert!(reference_sound_speed(&medium, &larger).is_err());
    medium.sound_speed = leto::Array3::from_elem([3, 3, 2], 1500.0);
    assert!(reference_sound_speed(&medium, &grid).is_err());
}

#[test]
fn mutable_tissue_speed_disables_homogeneous_broadcast() {
    use crate::heterogeneous::tissue::HeterogeneousTissueMedium;
    use crate::{AbsorptionTissueType, ArrayAccess, CoreMedium, MaterialFields};

    let grid = Grid::new(4, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousTissueMedium::new(grid.clone(), AbsorptionTissueType::Water);
    assert!(medium.is_homogeneous());
    medium.sound_speed_array_mut().unwrap()[[1, 1, 1]] = 3000.0;
    assert!(!medium.is_homogeneous());
    assert_eq!(reference_sound_speed(&medium, &grid).unwrap(), 3000.0);
    assert_eq!(medium.max_sound_speed().into_base(), 3000.0);
    let sampled = MaterialFields::sample(&medium, &grid);
    assert_eq!(sampled.c0[[1, 1, 1]], 3000.0);
    medium.sound_speed_array_mut().unwrap()[[1, 1, 1]] = f64::NAN;
    assert!(reference_sound_speed(&medium, &grid).is_err());
    assert!(medium.max_sound_speed().into_base().is_nan());
}

#[derive(Debug)]
struct ProceduralSpeed {
    calls: std::sync::atomic::AtomicUsize,
    homogeneous: bool,
    inclusion: f64,
}

impl crate::CoreMedium for ProceduralSpeed {
    fn sound_speed(&self, i: usize, j: usize, k: usize) -> Velocity<f64> {
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Velocity::from_base(if !self.homogeneous && (i, j, k) == (1, 1, 1) {
            self.inclusion
        } else {
            1500.0
        })
    }

    // The reference check samples density as well as speed (#1865), so this
    // medium answers with water's density instead of `unreachable!`.
    fn density(&self, _: usize, _: usize, _: usize) -> MassDensity<f64> {
        MassDensity::from_base(1000.0)
    }

    fn absorption(&self, _: usize, _: usize, _: usize) -> ReciprocalLength<f64> {
        unreachable!("speed reduction must not sample absorption")
    }

    fn nonlinearity(&self, _: usize, _: usize, _: usize) -> Dimensionless<f64> {
        unreachable!("speed reduction must not sample nonlinearity")
    }

    fn max_sound_speed(&self) -> Velocity<f64> {
        unreachable!("grid reference must not trust an unvalidated legacy maximum")
    }

    fn is_homogeneous(&self) -> bool {
        self.homogeneous
    }

    fn validate(&self, _: &Grid) -> kwavers_core::error::KwaversResult<()> {
        Ok(())
    }
}

#[test]
fn procedural_reference_scans_exactly_one_sample_per_grid_cell() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let grid = Grid::new(32, 32, 32, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = ProceduralSpeed {
        calls: AtomicUsize::new(0),
        homogeneous: false,
        inclusion: 3000.0,
    };
    let as_dyn: &dyn crate::CoreMedium = &medium;
    assert_eq!(reference_sound_speed(as_dyn, &grid).unwrap(), 3000.0);
    assert_eq!(medium.calls.load(Ordering::Relaxed), 32 * 32 * 32);

    medium.inclusion = f64::NAN;
    assert!(reference_sound_speed(&medium, &grid).is_err());

    medium.homogeneous = true;
    medium.calls.store(0, Ordering::Relaxed);
    assert_eq!(reference_sound_speed(&medium, &grid).unwrap(), 1500.0);
    assert_eq!(medium.calls.load(Ordering::Relaxed), 1);

    let mut empty_grid = grid;
    empty_grid.nx = 0;
    medium.calls.store(0, Ordering::Relaxed);
    assert!(reference_sound_speed(&medium, &empty_grid).is_err());
    assert_eq!(medium.calls.load(Ordering::Relaxed), 0);
}

/// A NaN, infinite or non-positive density is refused on the sampling path
/// every non-`MaterialFields` solver takes (GPU PSTD, Westervelt, the
/// cylindrical adapter, Python), by the same rule as
/// `MaterialFields::reference_speed`; `HeterogeneousMedium::density` passes
/// such a value through rather than flooring it to 1 kg/m³ (#1865).
#[test]
fn reference_refuses_invalid_density_cells() {
    use crate::MaterialFields;

    let grid = Grid::new(4, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(4, 3, 2, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, -1.0] {
        medium.density[[2, 1, 1]] = invalid;
        let err = reference_sound_speed(&medium, &grid).unwrap_err();
        assert!(err.to_string().contains("density"), "{invalid}: {err}");
        let sampled = MaterialFields::sample(&medium, &grid);
        assert!(sampled.reference_speed().is_err(), "{invalid}");
    }
}

#[test]
fn homogeneous_reference_refuses_nan_density() {
    let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(f64::NAN, 1500.0, 0.0, 0.0, &grid);
    assert!(reference_sound_speed(&medium, &grid).is_err());
}

/// The sampling path and the sampled-array path resolve one policy to one
/// `c_ref`, and both still refuse a NaN density whatever the policy (#1865).
#[test]
fn every_reference_policy_agrees_on_both_paths() {
    use super::reference_sound_speed_with;
    use crate::MaterialFields;
    use kwavers_math::fft::ReferenceSoundSpeed;

    let grid = Grid::new(2, 2, 1, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(2, 2, 1, false);
    medium.density.fill(1000.0);
    for (cell, speed) in [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
        .into_iter()
        .zip([1480.0, 1540.0, 1500.0, 3000.0])
    {
        medium.sound_speed[cell] = speed;
    }
    let sampled = MaterialFields::sample(&medium, &grid);
    // mean = (1480 + 1540 + 1500 + 3000) / 4 = 1880.
    for (policy, expected) in [
        (ReferenceSoundSpeed::Min, 1480.0),
        (ReferenceSoundSpeed::Mean, 1880.0),
        (ReferenceSoundSpeed::Max, 3000.0),
        (ReferenceSoundSpeed::Value(1600.0), 1600.0),
    ] {
        let label = format!("{policy:?}");
        let sampling = reference_sound_speed_with(&medium, &grid, policy).unwrap();
        assert_eq!(sampling, expected, "{label}");
        assert_eq!(
            sampled.reference_speed_with(policy).unwrap(),
            expected,
            "{label}"
        );
    }
    medium.density[[1, 1, 0]] = f64::NAN;
    let sampled = MaterialFields::sample(&medium, &grid);
    let err =
        reference_sound_speed_with(&medium, &grid, ReferenceSoundSpeed::Value(1500.0)).unwrap_err();
    assert!(err.to_string().contains("density"), "{err}");
    assert!(sampled
        .reference_speed_with(ReferenceSoundSpeed::Min)
        .is_err());
}
