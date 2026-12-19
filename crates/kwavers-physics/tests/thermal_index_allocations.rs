//! Thermal-index sample storage and successful-call allocation contract.

use aequitas::systems::si::quantities::{Frequency, Intensity, Length, Power};
use kwavers_physics::analytical::safety::{
    thermal_index_bone_combined, thermal_index_bone_non_scanning, thermal_index_bone_scanning,
    thermal_index_cranial, thermal_index_soft_tissue, BoneThermalDepthSample,
};
use mnemosyne::counting::{measure, CountingAllocator};
use mnemosyne::Mnemosyne;

#[global_allocator]
static GLOBAL: CountingAllocator<Mnemosyne> = CountingAllocator::new(Mnemosyne);

#[test]
fn thermal_index_valid_paths_allocate_nothing() {
    assert_eq!(
        std::mem::size_of::<BoneThermalDepthSample>(),
        3 * std::mem::size_of::<f64>()
    );
    let power: Power = Power::from_base(0.21);
    let frequency: Frequency = Frequency::from_base(1_000_000.0);
    let aperture: Length = Length::from_base(0.01);
    let sample = BoneThermalDepthSample {
        depth: Length::from_base(0.02),
        derated_power: Power::from_base(0.04),
        derated_ispta: Intensity::from_base(2500.0),
    };
    let samples = vec![sample; 4096];
    let (result, delta) = measure(|| {
        let tis = thermal_index_soft_tissue(power, frequency).expect("valid TIS");
        let scanning = thermal_index_bone_scanning(power, frequency).expect("valid scanning TIB");
        let tib =
            thermal_index_bone_non_scanning(&samples, aperture).expect("valid non-scanning TIB");
        let tic = thermal_index_cranial(power, aperture).expect("valid TIC");
        let combined = thermal_index_bone_combined(&[scanning], &[(tis, tib.index)])
            .expect("valid combination");
        (tis, tib.index, tic, combined)
    });
    assert_eq!(delta.allocations, 0);
    assert_eq!(delta.reallocations, 0);
    assert!((result.0 - 1.0).abs() < 1e-12);
    assert!((result.1 - 2.0).abs() < 1e-12);
    assert!((result.2 - 5.25).abs() < 1e-12);
    assert!((result.3 - 3.0).abs() < 1e-12);
}
