# kwavers-transducer changelog

## 9.0.0

### Breaking

- [major] Flexible-array tracking takes absolute 3-D positions, a length for
  the measurement standard deviation and a Horae instant. Migrate both the
  owned and caller-buffer paths using the example in the [README](README.md).
  Import tracking quantities from `flexible::calibration` so their Cargo
  identity matches Tyche and Horae. The self-calibration interval is still a
  duration. Supply all capture instants on the same clock.
- [major] Update geometry, history and calibration data consumers for typed
  snapshots, typed confidence and typed reference points. Confidence uses
  `1 / (1 + σ / 1 m)` and keeps the former SI score. The beamforming mesh
  continues to store metres.
- [major] The provider moves from tyche-core 0.7 to 0.8. The shared covariance
  assumes independent elements with identical observation schedules and
  noise. Filter arithmetic, exact observations, retry semantics and history
  ownership follow #2337. The core uses no heap allocation. Retaining one
  accepted snapshot costs 32 bytes per element plus metadata.

See [#2340](https://github.com/ryancinsight/kwavers/issues/2340).
