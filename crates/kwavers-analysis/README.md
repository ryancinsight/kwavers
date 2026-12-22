# kwavers-analysis

Analysis layer for [kwavers](https://github.com/ryancinsight/kwavers): signal processing,
beamforming support, validation, ML and uncertainty quantification, performance
measurement, and plotting/visualization.

Everything here runs *after* a field exists. The crate takes simulated or recorded data
and turns it into a result a study can report: a processed signal, a validated conservation
budget, an uncertainty interval, a performance profile, or a figure.

## What it provides

| Module | Responsibility |
|---|---|
| `signal_processing` | Filtering, envelope detection, spectral analysis of recorded traces |
| `conservation` | Mass/momentum/energy budgets over a run — the drift check for long integrations |
| `validation` | Convergence studies, analytical and benchmark comparisons |
| `ml` | Learned surrogates and uncertainty quantification |
| `performance` | Timing, throughput, and roofline-style measurement harnesses |
| `plotting` | Offline Iris HTML plots for pressure slices, point clouds, and time series |
| `testing` | Shared harness utilities for value-semantic result assertions |

Figures are generated from the data by committed plotting code, so a chapter figure or a
validation plot can always be regenerated from the run that produced it.

## Vortex rings

`signal_processing::azimuthal::ring_spectrum` takes uniformly spaced complex
pressure samples around one circle and a core phasor. Use counterclockwise
order with no duplicate endpoint. The signed target fraction includes every
angular bin in its denominator. A phase winding of +1 can coexist with
substantial power outside the +1 mode. The archived steered Case B plane
at radius 1.63 mm gives +1 turn, −31.44 dB null depth and 72.96% +1 power
in the laboratory frame. These values describe one ring, not an integrated
aperture or a steering-corrected spectrum.

For [#1980](https://github.com/ryancinsight/kwavers/issues/1980), run
`bash scripts/qualify_vortex.sh /path/to/athena` from the repository root
with the Athena #259 checkout. The isolated consumer compares direct
phase assignment with least-squares and sparse superpositions of focused
helical laws. It fits 64 angles and evaluates 128 disjoint angles at equal
RMS drive, using a free-space monopole model. The synthetic disc has its own
seed. It cannot reproduce the December 21 RAND64 study. The existing direct
phase law remains the default for focused arrays.

## Features

- `gpu-visualization` — enables provider-neutral visualization transfer. The
  application selects Leto host storage or the Hephaestus GPU provider; the
  analysis crate does not acquire devices or depend on WGPU. Backend selection
  is intentionally absent from `VisualizationConfig`; callers select once at
  the top-level Kwavers composition boundary and inject the returned provider.

## Documentation

- API reference: <https://docs.rs/kwavers-analysis>
- Workspace overview and crate map: [kwavers README](https://github.com/ryancinsight/kwavers#readme)

## License

MIT
