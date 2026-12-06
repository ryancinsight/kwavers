//! Public contract for the currently unsupported elevation-focus capability.

use aequitas::systems::si::quantities::{Frequency, Length, Velocity};
use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond};
use kwavers_grid::Grid;
use kwavers_signal::SineWave;
use kwavers_source::Source;
use kwavers_transducer::array_2d::{
    TransducerArray2D, TransducerArray2DBuilder, TransducerArray2DConfig,
};
use std::sync::Arc;

#[test]
fn elevation_focus_refusal_preserves_the_unfocused_wavefront() {
    let m = Length::from_unit::<Meter>;
    let speed = Velocity::from_unit::<MeterPerSecond>(1540.0);
    let frequency = Frequency::from_unit::<Hertz>(1e6);
    let grid = Grid::new(16, 16, 16, 0.5e-3, 0.5e-3, 0.5e-3).unwrap();
    let mut array = TransducerArray2D::new(
        TransducerArray2DConfig {
            number_elements: 1,
            element_length: m(4e-3),
            center_position: [m(4e-3); 3],
            ..Default::default()
        },
        speed,
        frequency,
    )
    .unwrap();
    array.set_signal(Arc::new(SineWave::new(1e6, 1.0, 0.0)));
    let mask = array.create_mask(&grid);
    assert!(mask.iter().any(|&value| value > 0.0));
    let sample = |a: &TransducerArray2D| {
        [0.0, 0.5e-3, 1.5e-3].map(|offset| {
            a.get_source_term(0.25e-6, 4e-3, 4e-3, 4e-3 + offset, &grid)
        })
    };
    let unfocused = sample(&array);
    assert!(unfocused.iter().all(|value| (value - 1.0).abs() < 1e-12));
    for distance in [5e-3, 50e-3] {
        let error = array.set_elevation_focus_distance(m(distance)).unwrap_err();
        assert_eq!(
            error,
            "Elevation focusing is not implemented for TransducerArray2D"
        );
        assert_eq!(array.elevation_focus_distance(), None);
        assert_eq!(array.create_mask(&grid), mask);
        assert_eq!(sample(&array), unfocused);
    }
    array.clear_elevation_focus_distance();
    assert_eq!(sample(&array), unfocused);

    for result in [
        TransducerArray2DBuilder::new()
            .with_elevation_focus(m(5e-3))
            .build(speed),
        TransducerArray2DBuilder::new()
            .with_elevation_focus(m(50e-3))
            .build_with_frequency(speed, frequency),
    ] {
        assert_eq!(
            result.unwrap_err(),
            "Elevation focusing is not implemented for TransducerArray2D"
        );
    }
}
