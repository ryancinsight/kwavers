# kwavers-transducer

High-level transducer devices for [kwavers](https://github.com/ryancinsight/kwavers):
focused bowls, phased/linear/matrix/2-D/hemispherical arrays, k-Wave array compatibility,
calibration, source factories, beamforming, passive acoustic mapping, and ultrafast
acquisition.

This is the device layer. It composes the excitation primitives of
[`kwavers-source`](https://docs.rs/kwavers-source) and the recording primitives of
[`kwavers-receiver`](https://docs.rs/kwavers-receiver) into the physical instruments a
study is actually run with — and the acquisition stacks that depend on their geometry.

## Device families

| Module | Devices |
|---|---|
| `basic` | `LinearArray`, `MatrixArray`, `PistonSource` |
| `transducers::focused` | Bowls, spherical caps, arcs, annular and multi-bowl arrays |
| `array_2d` | `TransducerArray2D` with curvature and per-element apodization |
| `curvilinear` | Convex/curved diagnostic arrays |
| `hemispherical` | `HemisphericalArray` with element state, steering, and sparse-array optimization |
| `flexible` | `FlexibleTransducerArray` plus `CalibrationManager` for measured geometry |
| `kwave_array` | `KWaveArray` — k-Wave off-grid source compatibility |
| `bulk_piezo` / `mems` | Element-level physical models |

## Acquisition stacks

| Module | Responsibility |
|---|---|
| `beamforming` | Delay-and-sum and adaptive beamformers over a `SensorArray` |
| `passive_acoustic_mapping` | PAM for cavitation localization |
| `ultrafast` | Plane-wave and diverging-wave sequence acquisition |
| `design` | Aperture design specs, array synthesis, focused-array propagation |
| `factory` | `SourceFactory` — configuration-driven device construction |

## Example

```rust
use std::sync::Arc;
use kwavers_signal::SineWave;
use kwavers_source::{apodization::HanningApodization, Source};
use kwavers_transducer::LinearArray;
use kwavers_grid::Grid;

let grid = Grid::new(64, 64, 64, 1e-4, 1e-4, 1e-4).unwrap();
let signal = Arc::new(SineWave::new(2.0e6, 1.0e6, 0.0));

// 64-element, 19.2 mm aperture at 2 MHz in soft tissue, Hanning-apodized.
let array = LinearArray::new(
    19.2e-3,
    64,
    (3.2e-3, 3.2e-3, 0.0),
    signal,
    1540.0,
    2.0e6,
    HanningApodization,
);

let mask = array.create_mask(&grid);
// The aperture occupies grid cells.
assert!(mask.iter().any(|&w| w > 0.0));
```

## Migrating flexible tracking from 8.x

Import the tracking quantities from `flexible::calibration`. They share the
Aequitas and Horae versions used by Tyche and Theia. A frame is a borrowed
slice of absolute XYZ points in one calibrated coordinate system. Convert
sensor units when decoding the frame, before entering the tracking loop.

```rust
use kwavers_transducer::flexible::calibration::{
    CalibrationManager, Instant, Length, Position, Time, units::{Millimeter, Millisecond},
};
let origin = Position::from_base(0.0_f64);
let points = [[origin + Length::from_unit::<Millimeter>(12.0), origin, origin]];
let sigma = Length::from_unit::<Millimeter>(0.1);
let at = Instant::new(Time::from_unit::<Millisecond>(10.0)).expect("finite time");
let mut manager = CalibrationManager::new();
let mut output = [[origin; 3]];
manager.process_external_tracking_into(&points, sigma, at, &mut output).expect("frame");
assert_eq!(manager.data().geometry_history[0].timestamp, at);
```

Pass the same point slice and instant to `FlexibleTransducerArray::update_geometry`.
The first manager sample at zero observes the prior. Later samples must advance
on the same clock. The filter assumes synchronous observations with identical
isotropic noise and independent tracks. Use separate filters for missed
observations or different noise schedules. Correlated measurements require
a different covariance model.

The owned API returns a vector of points. The reuse API writes a caller slice
only after validating every track. Both retain an independent history with
32 bytes of payload per element per successful frame. Clear or drain history
according to the application's retention policy. Clearing history does not
reset the filter clock. Confidence is a dimensionless heuristic
`1 / (1 + σ / 1 m)`. It is independent of the Kalman gain.

## Documentation

- API reference: <https://docs.rs/kwavers-transducer>
- Workspace overview and crate map: [kwavers README](https://github.com/ryancinsight/kwavers#readme)

## License

MIT
