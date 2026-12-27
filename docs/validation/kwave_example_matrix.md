# k-Wave example parity matrix

One row is one example. The key is the MATLAB original. The k-wave-python
and k-Wave.jl columns are ports of that example, or `none`. A port is not
a second row. A k-wave-python file or a Julia file with no MATLAB original
is its own row.

The status column tracks the dedicated canonical runners. A gap names a
missing capability. The hosted column separately tracks unmodified upstream
programs. Python pressure covers the solver calls in 29 Python programs,
including 53 solves. It does not certify every downstream plotting or
reconstruction operation in those examples. Julia run means the original
script executed and produced a finite, nonzero observation.

See [hosted validation](kwave_hosted_validation.md) for the independent
comparisons, legacy CPU suites, cache policy and numerical limits.

CI runs six paired KWave.jl drivers on Julia 1.12.6. The full suite also executes 14 upstream programs and checks their numerical output. Three interactive visualization examples require separate front ends. The Julia drivers have their own criteria and do not establish MATLAB parity.

The default PSTD gate is relative L2 < 0.01, relative L∞ < 0.05, and an RMS
ratio inside [0.99, 1.01]. A one-sample delay fails because the best integer
lag must be 0. That is the documented comparison criterion. A measured row
can carry a tighter bound, stated in its note: the homogeneous cases below
reproduced k-wave-python to about 1e-14 and are held to 1e-8. That
agreement is two float64 k-space updates: `Simulation.run` is the Rust
extension, initial pressure is copied into it, and setting pykwavers
`pml_alpha` to 0 moves only that side (L2 1.22) while k-wave-python is
still called once. FDTD dispersion is not given this bound, and this
suite does not use the loose solver profiles.

MATLAB filenames: `ucl-bug/k-wave` `41c8d07b6f66d5533ed9255b180541fcb486f425` (75 files).
k-wave-python: `waltsims/k-wave-python` `8a01d50d049a7c294d3084e0cff77e4acc1176f7` (51 example files, 7 of them legacy copies).
k-Wave.jl: `JClingo/k-wave-julia` `dc5649fb768b18d10c2705fbbd491cfc70437825` (17 example files).

Legacy copies, each an alias of the row above and not a second example:

- `legacy/ivp_photoacoustic_waveforms/ivp_photoacoustic_waveforms.py`
- `legacy/sd_focussed_detector_2D/sd_focussed_detector_2D.py`
- `legacy/sd_focussed_detector_3D/sd_focussed_detector_3D.py`
- `legacy/sd_directivity_modelling_2D/sd_directivity_modelling_2D.py`
- `legacy/pr_2D_FFT_line_sensor/pr_2D_FFT_line_sensor.py`
- `legacy/pr_3D_FFT_planar_sensor/pr_3D_FFT_planar_sensor.py`
- `legacy/na_controlling_the_pml/na_controlling_the_pml.ipynb`

Excluded, because it is a helper imported by the B-mode script and not an example:

- `legacy/us_bmode_linear_transducer/example_utils.py`

## Counts

- unique examples: 81
- MATLAB originals: 75
- with a k-wave-python port: 43
- with a k-Wave.jl port: 12
- with both ports: 10
- k-wave-python only: 1
- k-Wave.jl only: 5
- pass: 9
- fail: 0
- gap: 5
- not covered: 67

Regenerate a comparison with `scripts/run_kwave_example_parity.py`.
The script runs both solvers. It does not read a stored pressure file.

## Matrix

| id | title | category | MATLAB | k-wave-python | k-Wave.jl | hosted | features | kwavers runner | status | tier | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ivp_homogeneous_medium` | Homogeneous propagation medium | ivp | `example_ivp_homogeneous_medium.m` | `ivp_homogeneous_medium.py` | `KWave.jl/examples/ivp_homogeneous_medium_2d.jl` | Python pressure, Julia run | p0, power-law absorption, cartesian sensor, 2d | `ivp_homogeneous_medium` | pass | fast | k-wave-python 0.6.2 NumPy CPU, 50 cart2grid nodes, 604 steps: L2 3.2e-15, L∞ 3.7e-15, RMS ratio 1, lag 0. Bound L2/L∞ 1e-8. |
| `ivp_binary_sensor_mask` | Binary sensor mask | ivp | `example_ivp_binary_sensor_mask.m` | `ivp_binary_sensor_mask.py` | none | Python pressure | p0, power-law absorption, binary sensor, 2d | `ivp_binary_sensor_mask` | pass | fast | k-wave-python 0.6.2 NumPy CPU, 178-point arc, 604 steps: L2 3.2e-15, L∞ 4.3e-15, RMS ratio 1, lag 0. Bound L2/L∞ 1e-8. |
| `ivp_opposing_corners_sensor_mask` | Sensor mask by opposing corners | ivp | `example_ivp_opposing_corners_sensor_mask.m` | none | none | — | p0, cuboid sensor, 3d | missing | not_covered | scheduled | The cuboid is a binary mask once the two corners are expanded. No k-wave-python port. |
| `ivp_loading_external_image` | Loading an external image | ivp | `example_ivp_loading_external_image.m` | `ivp_loading_external_image.py` | none | Python pressure | p0, image initial pressure, 2d | missing | not_covered | fast | — |
| `ivp_heterogeneous_medium` | Heterogeneous propagation medium | ivp | `example_ivp_heterogeneous_medium.m` | `ivp_heterogeneous_medium.py` | `KWave.jl/examples/ivp_heterogeneous_medium_2d.jl` | Python pressure, Julia run | p0, heterogeneous sound speed and density, 2d | `ivp_heterogeneous_medium` | pass | fast | Heterogeneous sound speed and density PSTD parity fixed on main (#1566); verified live against k-wave-python 0.6.2 in k-Wave comparison CI. |
| `ivp_saving_movie_files` | Saving movie files | ivp | `example_ivp_saving_movie_files.m` | `ivp_saving_movie_files.py` | none | Python pressure | p0, 2d, movie output | missing | not_covered | fast | The comparable signal is the sensor pressure. The movie container is not a solver output. |
| `ivp_recording_particle_velocity` | Recording particle velocity | ivp | `example_ivp_recording_particle_velocity.m` | `ivp_recording_particle_velocity.py` | none | Python pressure | p0, particle velocity, 2d | `ivp_recording_particle_velocity` | pass | fast | Pressure and both staggered velocities at four nodes. Comparing to collocated ux and uy instead must fail the same gate. |
| `ivp_sensor_frequency_response` | Gaussian sensor frequency response | ivp | `example_ivp_sensor_frequency_response.m` | none | none | — | p0, sensor frequency response, 2d | missing | not_covered | fast | The Gaussian response is a filter on the recorded trace. No k-wave-python port. |
| `ivp_comparison_modelling_functions` | Comparison of modelling functions | ivp | `example_ivp_comparison_modelling_functions.m` | none | none | — | p0, kspaceSecondOrder, acousticFieldPropagator | missing | not_covered | fast | kspaceSecondOrder solves the homogeneous second-order pressure equation with power-law absorption, for which kwavers' dimension-agnostic first-order PSTD is exact (the example itself overlays the two). No new solver is needed; comparison script not yet written (#1513). |
| `ivp_setting_initial_gradient` | Initial pressure gradient | ivp | `example_ivp_setting_initial_gradient.m` | none | none | — | p0, initial particle velocity | missing | gap | none | Requires an acoustic initial particle velocity (source.ux/uy, or dp0dt). pykwavers.Source exposes initial pressure and an elastic initial displacement, not an acoustic u0. |
| `ivp_1D_simulation` | Simulations in one dimension | ivp | `example_ivp_1D_simulation.m` | `ivp_1D_simulation.py` | `KWave.jl/examples/ivp_1d_simulation.jl` | Python pressure, Julia run | p0, heterogeneous sound speed and density, 1d | `ivp_1D_simulation` | pass | fast | k-wave-python 0.6.2 NumPy CPU, sensors exactly on ±10 mm, 4267 steps: L2 3.30e-3, L∞ 3.14e-3, RMS ratio 1, lag 0. Bound is twice that L2 (6e-3). The residual is the layered interface, not a gain or a one-step delay. |
| `ivp_3D_simulation` | Simulations in three dimensions | ivp | `example_ivp_3D_simulation.m` | `ivp_3D_simulation.py` | `KWave.jl/examples/ivp_3d_simulation.jl` | Python pressure, Julia run | p0, 3d | missing | not_covered | scheduled | — |
| `ivp_axisymmetric_simulation` | Axisymmetric coordinate system | ivp | `example_ivp_axisymmetric_simulation.m` | none | none | — | p0, axisymmetric | missing | not_covered | fast | pykwavers.Simulation.set_axisymmetric exists. No k-wave-python port of this example. Parity is not claimed until a fresh run exists. |
| `ivp_photoacoustic_waveforms` | Photoacoustic waveforms in 1D, 2D, and 3D | ivp | `example_ivp_photoacoustic_waveforms.m` | `ivp_photoacoustic_waveforms.py` | `KWave.jl/examples/ivp_absorption_2d.jl` | Python pressure, Julia run | p0, 1d, 2d, 3d, analytical waveform | missing | not_covered | scheduled | The legacy script is the same example as the top-level port. |
| `tvsp_homogeneous_medium_monopole` | Monopole point source | tvsp | `example_tvsp_homogeneous_medium_monopole.m` | `tvsp_homogeneous_medium_monopole.py` | none | Python pressure | time-varying pressure source, power-law absorption, 2d | `tvsp_homogeneous_medium_monopole` | pass | fast | k-wave-python 0.6.2 NumPy CPU, one sensor, 604 steps: L2 6.5e-15, L∞ 1.3e-14, RMS ratio 1, lag 0. Bound L2/L∞ 1e-8. |
| `tvsp_homogeneous_medium_dipole` | Dipole point source | tvsp | `example_tvsp_homogeneous_medium_dipole.m` | `tvsp_homogeneous_medium_dipole.py` | none | Python pressure | dipole source, power-law absorption, 2d | `tvsp_homogeneous_medium_dipole` | pass | fast | k-wave-python 0.6.2, 604 steps: promoted after #1565/#1619 fixed velocity-source k-space kappa indexing. Held to the PSTD gate (L2 < 0.01, L∞ < 0.05, RMS [0.99, 1.01], lag 0). |
| `tvsp_transducer_field_patterns` | Transducer field patterns | tvsp | `example_tvsp_transducer_field_patterns.m` | none | none | — | focused source, time-varying pressure, 2d | missing | not_covered | fast | No k-wave-python port. A focused bowl or arc can be built from KWaveArray. |
| `tvsp_steering_linear_array` | Steering a linear array | tvsp | `example_tvsp_steering_linear_array.m` | `tvsp_steering_linear_array.py` | none | Python pressure | linear array, per-element delay, 2d | `tvsp_steering_linear_array` | pass | fast | k-wave-python 0.6.2 final pressure, PML interior 88×88: L2 3.2e-11, L∞ 5.1e-11. Bound 1e-8. |
| `tvsp_snells_law` | Snell's law and critical angle | tvsp | `example_tvsp_snells_law.m` | `tvsp_snells_law.py` | none | Python pressure | time-varying source, fluid interface, 2d | `tvsp_snells_law` | pass | fast | k-wave-python 0.6.2 final pressure, 1500/3000 interface, PML interior: L2 1.3e-11, L∞ 1.3e-11. Bound 1e-8. |
| `tvsp_doppler_effect` | Doppler effect | tvsp | `example_tvsp_doppler_effect.m` | `tvsp_doppler_effect.py` | none | Python pressure | moving source, 2d | missing | not_covered | fast | The example approximates motion with a sequence of source points. Not yet run. |
| `tvsp_slit_diffraction` | Diffraction through a slit | tvsp | `example_tvsp_slit_diffraction.m` | none | none | — | time-varying source, aperture, 2d | missing | not_covered | fast | No k-wave-python port. |
| `tvsp_3D_simulation` | Time-varying source in three dimensions | tvsp | `example_tvsp_3D_simulation.m` | `tvsp_3D_simulation.py` | none | Python pressure | time-varying source, 3d | missing | not_covered | scheduled | — |
| `tvsp_acoustic_field_propagator` | CW field from the acoustic field propagator | tvsp | `example_tvsp_acoustic_field_propagator.m` | none | none | — | acousticFieldPropagator, continuous wave | missing | not_covered | scheduled | acousticFieldPropagator computes the steady-state CW field in a homogeneous medium from an amplitude/phase map. kwavers covers that physics with PSTD steady-state extraction, Helmholtz FEM, BEM, RayleighSommerfeld/FNM, and angular_spectrum_cw (plane-to-plane). No new solver is needed; comparison script not yet written (#1513). |
| `tvsp_angular_spectrum` | Holographic projection with the angular spectrum | tvsp | `example_tvsp_angular_spectrum.m` | none | none | — | angular spectrum, continuous wave | missing | not_covered | fast | pykwavers.angular_spectrum_cw and backward_angular_spectrum_cw exist. No k-wave-python port of this example. |
| `tvsp_equivalent_source_holography` | Equivalent source holography | tvsp | `example_tvsp_equivalent_source_holography.m` | none | none | — | angular spectrum, holography | missing | not_covered | scheduled | Uses the angular-spectrum projector. No k-wave-python port. |
| `sd_focussed_detector_2D` | Focused detector in 2D | sd | `example_sd_focussed_detector_2D.m` | `sd_focussed_detector_2D.py` | none | Python pressure | p0, arc sensor, 2d | missing | not_covered | fast | The arc is a sensor mask, not a directional element. |
| `sd_focussed_detector_3D` | Focused detector in 3D | sd | `example_sd_focussed_detector_3D.m` | `sd_focussed_detector_3D.py` | none | Python pressure | p0, bowl sensor, 3d | missing | not_covered | scheduled | — |
| `sd_directivity_modelling_2D` | Sensor directivity in 2D | sd | `example_sd_directivity_modelling_2D.m` | `sd_directivity_modelling_2D.py` | `KWave.jl/examples/sd_sensor_directivity_2d.jl` | Python pressure, Julia run | directivity, 2d | missing | not_covered | fast | Does not use sensor.directivity_angle; sums a line binary sensor mask over each element. kwavers supports binary sensor masks, and a cached compare script exists (examples/sd_directivity_modelling_2D_compare.py). Live harness not yet wired (#1513). |
| `sd_directivity_modelling_3D` | Sensor directivity in 3D | sd | `example_sd_directivity_modelling_3D.m` | `sd_directivity_modelling_3D.py` | none | Python pressure | directivity, 3d | missing | not_covered | scheduled | Does not use sensor.directivity_angle; sums a planar binary sensor mask over each element. kwavers supports binary sensor masks, and a cached compare script exists (examples/sd_directivity_modelling_3D_compare.py). Live harness not yet wired (#1513). |
| `sd_sensor_directivity_2D` | Sensor element directivity in 2D | sd | `example_sd_sensor_directivity_2D.m` | none | none | — | directivity, 2d | missing | gap | none | pykwavers.Sensor now exposes directivity_angle, directivity_pattern ('pressure'/'gradient'), and directivity_size (wired into the PSTD solver), but live k-Wave parity runners for these examples are not yet wired (#1577). |
| `sd_directional_array_elements` | Focused array with directional elements | sd | `example_sd_directional_array_elements.m` | `sd_directional_array_elements.py` | none | Python pressure | directivity, array, 2d | missing | not_covered | fast | Does not use sensor.directivity_angle; sums a line binary sensor mask over each element. kwavers supports binary sensor masks; live harness not yet wired (#1513). |
| `pr_2D_FFT_line_sensor` | 2D FFT reconstruction, line sensor | pr | `example_pr_2D_FFT_line_sensor.m` | `pr_2D_FFT_line_sensor.py` | `KWave.jl/examples/pr_fft_reconstruction_2d.jl` | Python pressure, Julia run | p0, fft reconstruction, line sensor, 2d | missing | not_covered | fast | — |
| `pr_3D_FFT_planar_sensor` | 3D FFT reconstruction, planar sensor | pr | `example_pr_3D_FFT_planar_sensor.m` | `pr_3D_FFT_planar_sensor.py` | none | Python pressure | p0, fft reconstruction, 3d | missing | not_covered | scheduled | — |
| `pr_2D_TR_line_sensor` | 2D time reversal, line sensor | pr | `example_pr_2D_TR_line_sensor.m` | `legacy/pr_2D_TR_line_sensor/pr_2D_TR_line_sensor.py` | `KWave.jl/examples/pr_time_reversal_2d.jl` | Julia run | p0, time reversal, 2d | missing | not_covered | fast | — |
| `pr_2D_TR_circular_sensor` | 2D time reversal, circular sensor | pr | `example_pr_2D_TR_circular_sensor.m` | none | none | — | p0, time reversal, circular sensor, 2d | missing | not_covered | fast | No k-wave-python port. |
| `pr_3D_TR_planar_sensor` | 3D time reversal, planar sensor | pr | `example_pr_3D_TR_planar_sensor.m` | `legacy/pr_3D_TR_planar_sensor/pr_3D_TR_planar_sensor.py` | none | — | p0, time reversal, 3d | missing | not_covered | scheduled | — |
| `pr_3D_TR_spherical_sensor` | 3D time reversal, spherical sensor | pr | `example_pr_3D_TR_spherical_sensor.m` | none | none | — | p0, time reversal, 3d | missing | not_covered | scheduled | No k-wave-python port. |
| `pr_2D_TR_directional_sensors` | Time reversal with directional sensors | pr | `example_pr_2D_TR_directional_sensors.m` | none | none | — | time reversal, directivity, 2d | missing | gap | none | pykwavers.Sensor now exposes directivity_angle, directivity_pattern ('pressure'/'gradient'), and directivity_size (wired into the PSTD solver), but live k-Wave parity runners for these examples are not yet wired (#1577). |
| `pr_2D_TR_bandlimited_sensors` | Time reversal with bandlimited sensors | pr | `example_pr_2D_TR_bandlimited_sensors.m` | none | none | — | time reversal, sensor frequency response, 2d | missing | not_covered | fast | The band limit is a filter on the recorded trace. No k-wave-python port. |
| `pr_2D_TR_absorption_compensation` | Attenuation compensation by time reversal | pr | `example_pr_2D_TR_absorption_compensation.m` | none | none | — | time reversal, power-law absorption, 2d | missing | not_covered | fast | No k-wave-python port. |
| `pr_2D_TR_time_variant_filtering` | Attenuation compensation by time-variant filtering | pr | `example_pr_2D_TR_time_variant_filtering.m` | none | none | — | time reversal, time-variant filter, 2d | missing | not_covered | scheduled | No k-wave-python port. The filter is part of the reconstruction, not a missing wave solver. |
| `pr_2D_TR_autofocus` | Automatic sound-speed selection | pr | `example_pr_2D_TR_autofocus.m` | none | none | — | time reversal, sound-speed search, 2d | missing | not_covered | scheduled | No k-wave-python port. Several forward runs at different sound speeds. |
| `pr_2D_TR_iterative` | Iterative image improvement by time reversal | pr | `example_pr_2D_TR_iterative.m` | none | none | — | time reversal, iteration, 2d | missing | not_covered | scheduled | No k-wave-python port. |
| `pr_2D_adjoint` | Iterative reconstruction with the adjoint | pr | `example_pr_2D_adjoint.m` | none | none | — | adjoint, iteration, 2d | missing | not_covered | scheduled | No k-wave-python port. pykwavers has time_reversal_reconstruction; an adjoint-iteration match is not yet run. |
| `at_array_as_source` | Source defined by an array transducer | at | `example_at_array_as_source.m` | `legacy/at_array_as_source/at_array_as_source.py` | none | — | kWaveArray, off-grid source, 3d | missing | not_covered | scheduled | pykwavers.KWaveArray and Source.from_kwave_array exist. |
| `at_array_as_sensor` | Sensor defined by an array transducer | at | `example_at_array_as_sensor.m` | `legacy/at_array_as_sensor/at_array_as_sensor.py` | none | — | kWaveArray, off-grid sensor, 3d | missing | not_covered | scheduled | — |
| `at_circular_piston_3D` | Circular piston in 3D | at | `example_at_circular_piston_3D.m` | `legacy/at_circular_piston_3D/at_circular_piston_3D.py` | none | — | disc source, 3d | missing | not_covered | scheduled | — |
| `at_circular_piston_AS` | Circular piston, axisymmetric | at | `example_at_circular_piston_AS.m` | `legacy/at_circular_piston_AS/at_circular_piston_AS.py` | none | — | disc source, axisymmetric | missing | not_covered | scheduled | — |
| `at_focused_bowl_3D` | Focused bowl in 3D | at | `example_at_focused_bowl_3D.m` | `legacy/at_focused_bowl_3D/at_focused_bowl_3D.py` | none | — | bowl source, 3d | missing | not_covered | scheduled | — |
| `at_focused_bowl_AS` | Focused bowl, axisymmetric | at | `example_at_focused_bowl_AS.m` | `legacy/at_focused_bowl_AS/at_focused_bowl_AS.py` | none | — | bowl source, axisymmetric | missing | not_covered | scheduled | — |
| `at_focused_annular_array_3D` | Focused annular array | at | `example_at_focused_annular_array_3D.m` | `legacy/at_focused_annular_array_3D/at_focused_annular_array_3D.py` | none | — | annular array, 3d | missing | not_covered | scheduled | — |
| `at_linear_array_transducer` | Linear array transducer | at | `example_at_linear_array_transducer.m` | `legacy/at_linear_array_transducer/at_linear_array_transducer.py` | none | — | linear array, 3d | missing | not_covered | scheduled | — |
| `us_defining_transducer` | Defining an ultrasound transducer | us | `example_us_defining_transducer.m` | `legacy/us_defining_transducer/us_defining_transducer.py` | `KWave.jl/examples/us_phased_array_3d.jl` | Julia run | kWaveTransducer, 3d | missing | not_covered | scheduled | pykwavers.TransducerArray2D covers a flat array, not the full kWaveTransducer elevation model. Not yet compared. |
| `us_beam_patterns` | Ultrasound beam patterns | us | `example_us_beam_patterns.m` | `legacy/us_beam_patterns/us_beam_patterns.py` | none | — | kWaveTransducer, beam pattern, 3d | missing | not_covered | scheduled | — |
| `us_transducer_as_sensor` | Ultrasound transducer as a sensor | us | `example_us_transducer_as_sensor.m` | none | none | — | kWaveTransducer, receive, 3d | missing | not_covered | scheduled | No k-wave-python port. |
| `us_bmode_linear_transducer` | B-mode image, linear transducer | us | `example_us_bmode_linear_transducer.m` | `legacy/us_bmode_linear_transducer/us_bmode_linear_transducer.py` | none | — | kWaveTransducer, b-mode, many scan lines | missing | not_covered | scheduled | — |
| `us_bmode_phased_array` | B-mode image, phased array | us | `example_us_bmode_phased_array.m` | `legacy/us_bmode_phased_array/us_bmode_phased_array.py` | none | — | phased array, b-mode | missing | not_covered | scheduled | — |
| `na_controlling_the_PML` | Controlling the absorbing boundary | na | `example_na_controlling_the_PML.m` | `na_controlling_the_PML.py` | none | Python pressure | pml size, pml alpha, pml inside | missing | not_covered | fast | pykwavers exposes PML size, per-axis alpha, and inside/outside. The legacy notebook is the same example. |
| `na_source_smoothing` | Source smoothing | na | `example_na_source_smoothing.m` | `na_source_smoothing.py` | none | Python pressure | source smoothing, 2d | missing | not_covered | fast | — |
| `na_filtering_part_1` | Filtering a delta-function source, part 1 | na | `example_na_filtering_part_1.m` | `na_filtering_part_1.py` | none | Python pressure | time-varying source, band-limit filter, 2d | missing | not_covered | fast | — |
| `na_filtering_part_2` | Filtering a delta-function source, part 2 | na | `example_na_filtering_part_2.m` | `na_filtering_part_2.py` | none | Python pressure | time-varying source, band-limit filter, 2d | missing | not_covered | fast | — |
| `na_filtering_part_3` | Filtering a delta-function source, part 3 | na | `example_na_filtering_part_3.m` | `na_filtering_part_3.py` | none | Python pressure | time-varying source, band-limit filter, 2d | missing | not_covered | fast | — |
| `na_modelling_absorption` | Power-law absorption | na | `example_na_modelling_absorption.m` | none | none | — | power-law absorption, dispersion, 2d | missing | not_covered | fast | No k-wave-python port. The homogeneous and monopole runners already exercise alpha_coeff 0.75. |
| `na_modelling_nonlinearity` | Nonlinear propagation | na | `example_na_modelling_nonlinearity.m` | `na_modelling_nonlinearity.py` | `KWave.jl/examples/tvsp_nonlinear_propagation_1d.jl` | Python pressure, Julia run | nonlinearity, power-law absorption, 2d | missing | not_covered | scheduled | pykwavers.SolverType.Nonlinear and Medium.nonlinearity exist. |
| `na_optimising_performance` | Optimising k-Wave performance | na | `example_na_optimising_performance.m` | `na_optimising_performance.py` | none | Python pressure | p0, grid-size sweep | missing | not_covered | scheduled | A performance sweep of otherwise ordinary initial-value runs. |
| `cpp_running_simulations` | Running C++ simulations | cpp | `example_cpp_running_simulations.m` | none | none | — | kspaceFirstOrder-OMP, hdf5 | missing | gap | none | The example launches kspaceFirstOrder-OMP and reads its HDF5 output. kwavers does not drive that binary. The wave problem it submits is an ordinary fluid initial-value run, the same class as ivp_homogeneous_medium, not a separate equation. |
| `cpp_io_in_parts` | Saving input files in parts | cpp | `example_cpp_io_in_parts.m` | none | none | — | hdf5 input splitting, kspaceFirstOrder-OMP | missing | gap | none | The example splits one k-Wave HDF5 input across files for the C++ solver. kwavers does not write that input format. |
| `ewp_layered_medium` | Explosive source in a layered elastic medium | ewp | `example_ewp_layered_medium.m` | none | `KWave.jl/examples/ewp_elastic_2d.jl` | Julia run | elastic, p and s waves, 2d | missing | not_covered | scheduled | pykwavers.SolverType.Elastic and ElasticPSTD exist. k-wave-python rejects elastic media (kWaveMedium.sound_speed_shear raises NotImplementedError), so a fresh reference needs MATLAB pstdElastic2D or KWave.jl. |
| `ewp_plane_wave_absorption` | Elastic plane-wave absorption | ewp | `example_ewp_plane_wave_absorption.m` | none | none | — | elastic, absorption, 2d | missing | not_covered | fast | Same reference limit as ewp_layered_medium: no elastic k-wave-python solver. |
| `ewp_shear_wave_snells_law` | Shear waves and critical-angle reflection | ewp | `example_ewp_shear_wave_snells_law.m` | none | none | — | elastic, mode conversion, 2d | missing | not_covered | scheduled | Same reference limit as ewp_layered_medium. |
| `ewp_3D_simulation` | Elastic simulation in three dimensions | ewp | `example_ewp_3D_simulation.m` | none | none | — | elastic, 3d | missing | not_covered | scheduled | Same reference limit as ewp_layered_medium. |
| `diff_homogeneous_medium_diffusion` | Heat diffusion in a homogeneous medium | diff | `example_diff_homogeneous_medium_diffusion.m` | none | `KWave.jl/examples/diff_bioheat_1d.jl` | Julia run | heat diffusion | missing | not_covered | fast | pykwavers.ThermalSimulation exists. k-wave-python has no kWaveDiffusion, so the reference is not regenerable from that package. |
| `diff_homogeneous_medium_source` | Constant rate of heat deposition | diff | `example_diff_homogeneous_medium_source.m` | none | none | — | heat source, bioheat | missing | not_covered | fast | Same reference limit as diff_homogeneous_medium_diffusion. |
| `diff_binary_sensor_mask` | Thermal binary sensor mask | diff | `example_diff_binary_sensor_mask.m` | none | none | — | heat diffusion, binary sensor | missing | not_covered | fast | Same reference limit as diff_homogeneous_medium_diffusion. |
| `diff_focused_ultrasound_heating` | Heating by a focused ultrasound transducer | diff | `example_diff_focused_ultrasound_heating.m` | none | none | — | acoustic heating, bioheat, 2d | missing | not_covered | scheduled | The acoustic leg can use k-wave-python; the thermal leg cannot. Not yet run. |
| `kwave_python_checkpointing` | k-wave-python checkpoint and restart | cpp | none | `legacy/checkpointing/checkpoint.py` | none | — | checkpoint, restart | missing | not_covered | fast | k-wave-python example with no MATLAB twin. pykwavers has run_to_checkpoint and run_from_checkpoint. |
| `kwave_jl_us_beamforming_2d` | k-Wave.jl delay-and-sum beamforming | us | none | none | `KWave.jl/examples/us_beamforming_2d.jl` | Julia run | delay and sum, 2d | missing | not_covered | fast | Julia example with no MATLAB twin. The existing compare script reads a cached report; it is not a fresh comparison. |
| `kwave_jl_tvsp_homogeneous_medium_2d` | k-Wave.jl line-source tone burst | tvsp | none | none | `KWave.jl/examples/tvsp_homogeneous_medium_2d.jl` | Julia run | time-varying source, line source, 2d | missing | not_covered | fast | The file cites example_tvsp_homogeneous_medium_2D.m, which is not in the k-Wave 1.4 example set. It is not the monopole or the dipole. |
| `kwave_jl_vis_cairomakie_2d` | k-Wave.jl CairoMakie figures | vis | none | none | `KWave.jl/examples/vis_cairomakie_2d.jl` | — | plotting | missing | not_covered | none | Plotting demo. It does not define a separate wave problem. |
| `kwave_jl_vis_glmakie_interactive` | k-Wave.jl interactive GLMakie view | vis | none | none | `KWave.jl/examples/vis_glmakie_interactive.jl` | — | plotting | missing | not_covered | none | Interactive plotting demo. It does not define a separate wave problem. |
| `kwave_jl_vis_wglmakie_notebook` | k-Wave.jl notebook plots | vis | none | none | `KWave.jl/examples/vis_wglmakie_notebook.jl` | — | plotting | missing | not_covered | none | Notebook plotting demo. It does not define a separate wave problem. |
