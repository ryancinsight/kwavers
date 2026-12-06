# Photoacoustic typed-API migration (#1564)

The typed photoacoustic stack landed in the three slices merged as
PR #1582 (typed thermoelastic law), PR #1588 (canonical medium
coefficient and typed acquisition/pressure boundaries), and PR #1599
(typed simulator configuration and single-owner spectral fields).
This note records the SemVer verdict and the performance evidence
that closed #1564's remaining qualification items.

## SemVer verdict: major for imaging, physics, and simulation

Versions are unchanged in the library commits (this repository bumps
manifest versions only in release commits); the next release of each
package below must be a major bump carrying this break.

| Package | Baseline | Verdict | Evidence |
| --- | --- | --- | --- |
| kwavers-imaging | crate-kwavers-imaging-v5.0.0 | major | cargo-semver-checks 0.51.0: "semver requires new major version: 4 major and 0 minor checks failed" |
| kwavers-physics | kwavers-physics-v6.0.0 | major | cargo-semver-checks 0.51.0: "semver requires new major version: 4 major and 0 minor checks failed" |
| kwavers-simulation | kwavers-simulation-v6.0.0 | major | manual source-verified break (below); the tool reported no break with 31 skipped checks, a coverage gap that does not override the diff |

Breaking changes a downstream consumer must migrate:

- `kwavers-simulation`: `PhotoacousticSimulator::parameters()` now
  returns `&TypedPhotoacousticParameters` instead of
  `&PhotoacousticParameters` (source-verified:
  `simulator.rs` field and getter types changed). Read
  `.wavelengths[i].in_unit::<Nanometer>()`, `.gruneisen.into_base()`,
  and `.laser_fluence` (a Hyperion `EnergyFluence`) from the typed
  configuration. Construct typed simulators with
  `PhotoacousticSimulator::new_typed(grid, typed_parameters, medium)`;
  the legacy `new()` constructor remains as an adapter.
- `kwavers-imaging`: legacy scalar configuration fields on
  `PhotoacousticSolverConfig` / `PhotoacousticAcousticConfig`
  (for example `pulse_duration_s`, `incident_fluence_j_m2`,
  `speed_of_sound_m_s`), `PhotoacousticValidationReport::wavelength_nm`,
  and `PhotoacousticSignalSet::sampling_frequency_hz` were replaced by
  dimensional quantities. Convert once at the boundary with
  `TypedPhotoacousticParameters::try_from(legacy_parameters)` and read
  fields with cycling units (`in_unit`, `into_base`).
- `kwavers-physics`: `GrueneisenModel` now stores `Dimensionless`,
  `ReciprocalTemperature`, and `ThermodynamicTemperature` (the public
  fields `t_ref_celsius` among others changed), and
  `ThermoelasticReport` fields (`absorbed_energy_density_j_m3`,
  `initial_pressure_pa`) changed type. The previous scalar
  constructors and `evaluate` remain as compatibility adapters;
  direct field users migrate to typed constructors or `into_base()`
  reads.

Additive, non-breaking parts: `new_typed` constructors,
`TypedInitialPressure` quantity accessors, and the shared typed
pressure kernel in kwavers-physics.

## Performance evidence (legacy vs typed spectral path)

Criterion bench `photoacoustic_pipeline` (`crates/kwavers/benches/photoacoustic_pipeline.rs`,
32x32x16 grid, release bench profile, sample size 10, warm-up 1 s,
measurement 5 s per function), run twice on the same Windows host at
main `e33f3cd`:

| Benchmark | Run 1 median [95% CI] | Run 2 median [95% CI] |
| --- | --- | --- |
| `spectral_legacy` | 926.18 ms [923.28, 929.77] | 915.17 ms [913.17, 917.14] |
| `spectral_typed_owned` | 927.47 ms [925.83, 929.12] | 915.26 ms [913.71, 916.96] |

The typed-owned path differs by +0.14% in run 1 and +0.01% in run 2,
with overlapping intervals both times; both paths drift together
between runs (-1.2%), so the relative comparison is the signal: no
measurable regression. Structurally, the typed owned spectral path
removes one `f64` fluence buffer per wavelength (the allocation
identity regression
`owning_typed_spectral_output_matches_legacy_and_moves_fluence_buffer`
asserts the buffer is moved, not copied).

Other stages on the same runs (run 1): `fluence` 229.90 ms,
`initial_pressure` 118.67 us, `simulate` 174.25 ms.

These are single-host wall-clock measurements with the bench's small
sample size; they support "no regression on this host" and are not a
cross-platform performance claim.
