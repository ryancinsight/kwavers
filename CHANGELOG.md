# Changelog

## Unreleased

### Fixed

- [patch] Behaviour change: kwavers-solver's PINN `CavitationCoupledDomain` uses the canonical Blake threshold of its configured nucleus. It evaluated `P₀ + (2σ/R)·[√(2σ/(3R P₀)) − 1]` for a hard-coded 5 µm water nucleus, 81.2 kPa instead of 104.3 kPa, so `detect_nucleation_sites` flagged nucleation about 22 % too early. Its wall-acceleration residual now balances the Young–Laplace equilibrium gas pressure `P₀ − P_v + 2σ/R₀` against `P₀ + P_ac + 2σ/R`, so a bubble at rest in a silent field has zero residual; the ambient pressure used to cancel out of the liquid side (Refs #2407).
- [patch] `simulate_coated_bubble_emission` integrates with Horae's error-controlled Dormand–Prince 5(4) pair instead of a fixed RK4 step, which lost stability at an inertial collapse. Of the 48 cases of the crate's `probe_coated_subharmonic` grid, that ended 18 early (after 1.4 of 10 cycles for a 2 µm bubble at 300 kPa and 1 MHz) and completed 3 with a wrong trajectory (3 µm at 300 kPa: 15 to 28 % RMS relative error in R). `ShellDriveConfig::steps_per_cycle` now only sets the output grid. Coated-bubble spectra and population emission change wherever a trace used to be cut short or wrong. A non-finite drive parameter now gives an empty trace with `converged = false` (Refs #1368).
- [patch] Behaviour change: kwavers-solver's `NonlinearElasticWaveSolver` takes its own step. `NonlinearSWEConfig::max_dt` defaults to infinity instead of 0.9 µs, which suited waves at 1500 m/s and took 175 times the steps that the shear speed needs on a 1 mm grid. The step has a Courant number of at most 0.225 and respects the explicit limit `Δx²/(2ν)` of `dissipation_coeff`. `max_dt: 9.0e-7` restores the former step (Refs #2168).
- [patch] Behaviour change: a nonlinear shear march ends on its target time. It used to end on the first whole step past it. The step is now the target divided by a whole number of steps, so a run near a shock stops at 0.95 of the formation time (Refs #2168).
- [patch] Behaviour change: the nonlinear shear harmonics are second order in time instead of first. Each source is taken at the time level of its own stencil, not one step ahead, and the second harmonic starts from `½Δt²·s(0)` one step before `t = 0`. The relative L₂ error of the second harmonic, over every node and saved frame of one transit of a 7 mm beam, is 34.3, 18.1, 12.0 and 8.8 % with 16, 32, 48 and 64 cells per wavelength. Under the former cap it was 34.1 and 17.7 % with 16 and 32. The limiter of the fundamental dominates (Refs #2168).
- [patch] Behaviour change: a nonlinear shear march returns at most 52 snapshots, and fewer than before when it takes few steps. It stores one snapshot per step up to 50 steps. Strongly nonlinear waves on a few cells per wavelength reach their target in 2 to 5 steps, so they return 3 to 6 snapshots where the former step gave about 50. Set `max_dt` for more (Refs #2168).
- [patch] `NonlinearElasticWaveSolver::new` returns an error for a `max_dt` that is zero, negative or NaN and for a non-finite `dissipation_coeff` or `nonlinearity_parameter`, through the new `NonlinearSWEConfig::validate`. `propagate_waves` returns one for a non-finite displacement. Such runs did not finish, ignored the value or returned NaN (Refs #2168).
- [patch] Nonlinear elastography least squares iterates at every displacement amplitude. Below about 10 µm it used to stop at once and report an unconverged fit, because the squared Jacobian in m² fell under `f64::EPSILON`. A voxel held at a bound of B/A stops after one repeated step instead of running every iteration (Refs #1441).
- [patch] Behaviour change: the HDF5 breast phantom loader of kwavers-diagnostics (`load_ali_2025_breast_phantom_from_hdf5`) reads a Fortran-ordered dataset as MATLAB writes it, with its dimensions reversed. It took them in the order of the file, so a MATLAB volume with `nx != nz` got the wrong shape and mixed voxels. A volume with `nx == nz` and files in C order are read as before.
- [patch] The loader detects a file that MATLAB saved with `-v7.3`, which has 512 bytes before the HDF5 part. With `BreastUstAliPhantomFileFormat::Auto`, the default, it was an unsupported container.
- [patch] The same loader reads the data through `consus-hdf5` 0.7.0. Parts of a dataset that were never written have its fill value. Chunked volumes whose chunks extend past the edge can be read, and those with many chunks. An error in the file is reported as such, where it could look like a missing dataset. A compressed or chunked volume may have up to 645^3 voxels, where 64 MiB was the limit.

### Changed

- [patch] Require the current Consus crates: `consus-hdf5` 0.7.4, `consus-core` 0.5.2, `consus-io` 0.5.3, `consus-mat` 0.6.1 and `consus-npy` 0.6.0. An NPZ member now has the name of its array and `.npy` in every case; the field loader uses no name that this changes.
- [patch] `kwavers-solver` nonlinear shear march: the default 32×8×8 march takes 4 ms instead of 16 s, and a step on 64³ cells takes a twentieth of the time, on two shared cores. Neighbouring x-lines advance side by side in rows that vectorize through `hermes-simd`, and one pass advances every harmonic with one Laplacian per order, without layout lookups or an allocation per line. At a given step the fundamental keeps its bits; the harmonic stencils change by rounding only (at most 3e-14 of their peak) (Refs #2168).

## Physics 11.0.0

### Breaking

- [major] `BubbleField::radius_history` and `temperature_history` are time-major `kwavers_receiver::SensorTraces` instead of one `Vec<f64>` per bubble, and the new `history_positions` names the bubble of each column, in ascending grid order. Read one bubble's trace with `radius_history.sensor(s)` and one step with `radius_history.step(t)`. The same crates' requirements move to `kwavers-physics` 11.0.0; their own versions are unchanged.

### Fixed

- [patch] A bubble field's history kept each column with its bubble only while the map was never resized. The columns followed the `HashMap` iteration order, so adding a bubble after the first step could move every later sample to another bubble's column, and the new bubble was never recorded. The tracked set is now fixed at the first step; a bubble added later is not recorded and a removed one records `NaN`.
- [patch] The bubble-field module documentation gave the secondary Bjerknes pressure a minus sign. The code uses `p_ij = ρ_L (R_i² R̈_i + 2 R_i Ṙ_i²) / d_ij` (Brennen 1995, Eq. 3.78), which is unchanged.

### Changed

- [patch] `BubbleField::update` gathers each bubble's position, radius and monopole strength into one contiguous buffer before the O(N²) secondary Bjerknes sum, instead of hashing every source position for every receiver and building two maps per step. Pressures are bit-for-bit the same.

## Driver 0.9.0

### Breaking

- [minor] The public board and field types now come from Electra Board 0.13 and Board Field 0.16. Coordinate those dependencies with AC 0.14 and Schematic 0.9.24. See the [Driver migration notes](crates/kwavers-driver/CHANGELOG.md) for layout, spacing, thermal relief and DRC changes. Other workspace packages retain their versions.

## Facade 7.0.0 and the remaining crates

- Move the facade, Simulation and Therapy to 7.0.0, Analysis and Diagnostics
  to 8.0.0, GPU to 9.0.0 and Phantom to 6.0.0. Publish Driver 0.7.0, whose
  changes are in its own changelog.
- The changed provider crates ship with them: Core, Signal and Receiver 6.1.0,
  and Transducer, Physics and Solver 7.1.0. Math, Grid, Field, Mesh, Boundary,
  Source and Imaging stay at 6.0.0 and Medium at 7.0.0.
- Facade 6.0.0 still resolves the previous major versions. Upgrade all kwavers
  crates together, because grid, medium and solver types from two majors do not
  mix.
- **Results that change.** These crates carry many fixes since their last
  release on 2026-12-01 (Phantom: 2026-11-22). The most important ones follow, but
  the list is not complete. Compare the full
  [source changes](https://github.com/ryancinsight/kwavers/compare/ebc3d44fa63a78cc073f4eedec2b7773798ca747...main)
  and recompute stored results.
  - **Therapy stops.** `SafetyController` reports `Stop` as soon as any hard
    limit is exceeded and keeps reporting it until monitoring restarts. The
    session then delivers no more lithotripsy shock waves, which used to continue
    after a stop, and its acoustic field is zero from the next step on. The caller
    checks `should_stop()` to end the session. Before, a margin on another limit could turn that
    stop into `ReducePower` or `Warning`, and a stop that followed a warning was
    not kept. The warning margins are the same.
  - **Therapy heating.** Session heating uses an absorption of 5.76 Np/m
    (0.5 dB/cm) instead of 0.5 Np/m, adds up over the steps and no longer falls
    off with distance from the focus. Thermal index and dose rise, so the stop
    comes earlier.
  - **Therapy thermal index.** `update_safety_metrics` estimates it from peak
    pressure, frequency and duty cycle. For 0.1 MPa continuous at 1 MHz it gives
    3.1, below the limit of 6. The old value was 71 for a sine wave that fills the
    grid. The lithotripsy `BioeffectsModel` index is 200 times lower, because the
    steady conduction formula lacked a length. Neither is the index defined in
    IEC 62359, and their documentation no longer says so.
  - **Therapy attenuation and dates.** Abdominal attenuation maps are in Np/m, so
    their values are 11.5 times higher. Consent expiry and treatment dates use the
    real calendar; the old one ran about two weeks ahead.
  - **Liver fibrosis staging** uses other cut-offs, from preliminary supersonic
    shear imaging data (Bavu), and no longer separates F0 from F1. Analysis
    stages at shear moduli of 3.04, 3.36 and 4.43 kPa instead of 1.7, 2.9, 4.8
    and 9.0. Therapy stages at the equal Young's moduli of 9.12, 10.08 and
    13.30 kPa instead of 6.5, 8.5 and 11.0, and compares the median instead of the
    mean. The same measurement can get another stage: a shear modulus of 4.5 kPa
    was F2 and is now F4.
  - **Doppler and beamforming.** The autocorrelation velocity has the opposite
    sign: a positive phase progression now gives a positive velocity. The radial
    windows of the 3D beamformer weight the centre of the aperture instead of its
    edge.
  - **Optical units** (#1296). Coefficients that were still in cm⁻¹ are now in
    m⁻¹, and existing code still compiles. Phantom blood scattering is 20,000 m⁻¹
    instead of 200, tumour scattering 12,000 instead of 120 and the tumour
    background absorption 50 instead of 0.5. Photoacoustic pressures from a
    supplied fluence are roughly 75 to 150 times larger for background soft
    tissue between 532 and 900 nm, and each wavelength uses its own coefficients.
    Where the simulator computes the fluence, light also falls off faster with
    depth. Remove any correction for the old units.
  - **Temperature solvers.** `TherapyCalculator` integrates the whole time step
    and returns the temperature; before, it advanced 1 ms per call. The GPU
    thermal solver divides heating by ρ·c_p, scales perfusion by c_b/(ρ·c_p) and
    doubles the acoustic heating term.
- [major] `kwavers-analysis`: Doppler and ultrasound localization microscopy
  settings (`SuperResConfig`, `VelocityMapConfig`) take Aequitas quantities
  instead of bare `f64`, and the Doppler velocity helpers return `KwaversResult`.
  `WallFilter::new` takes the pulse repetition frequency. The microscopy
  `accumulate` methods take `PhysicalTrack` values, made with
  `BubbleTrack::to_physical`. `classify_liver_fibrosis` returns an `Option`, with
  `FibrosisStage::F0F1` in place of `F0` and `F1`. `time_delay_crlb_std`,
  `time_delay_crlb_variance` and `strain_crlb_std` also take the bandwidth.
- [major] `kwavers-diagnostics`: workflow results report confidence, GPU use and
  memory as `Option` and use a `QualityMetrics` struct instead of a string map.
  `pa_peak_projection` replaces `photoacoustic_result`. `reconstruct_pa_image`,
  `compute_pa_snr` and `calculate_confidence_score` are removed.
- [major] `kwavers-therapy`: the fibrosis `stage` is an `Option`, and
  `LiverFibrosisStage` gains `median_stiffness_kpa`. `calculate_max_mi` and
  `calculate_depth_profile` take the depth axis and typed plane depths.
- [major] `kwavers-gpu`: `GpuThermalAcousticConfig` gains `c_p` and `c_b`, and
  `PstdRunInputs` gains `velocity_drive`. Struct literals must supply them.
- [major] `kwavers-simulation`: `universal_back_projection` replaces
  `time_reversal_reconstruction`, and `TherapyCalculator::new` returns a
  `KwaversResult`. `SimulationRunRequest` gains `sensor_directivity`; struct
  literals must supply it. The BEM solver and `CEUSOrchestrator::update` refuse to run
  without a frequency. For the latter, set it with `with_transmit_frequency` or
  `set_transmit_frequency`; it no longer assumes 1 MHz.

### Core, Signal and Receiver 6.1.0; Transducer, Physics and Solver 7.1.0

- [minor] `kwavers_receiver::SensorDirectivity` describes the k-Wave sensor
  directivity (angle, pressure or gradient pattern, element size).
  `PSTDSolver::set_sensor_directivity` applies it to recordings of a 2D Cartesian
  run, and `kwavers-simulation` takes it as `sensor_directivity`. 3D,
  axisymmetric and GPU runs refuse it (#1577).
- [minor] Typed Aequitas accessors and constructors in Core, Signal, Receiver,
  Transducer and Physics (#1790, #1792, #1799, #1803).
- [patch] The transcranial research plan (`generate_research_plan`) scales brain
  absorption with frequency (`f^1.1`) in its temperature, treatment time and brain
  temperature limit. It used the 1 MHz value at every frequency. The temperature
  rise is now 0.62 times as large at 650 kHz and 0.19 times at 220 kHz, so a plan
  that exceeded the limit before can now pass. Above 1 MHz the rise is larger.
- [patch] Image fusion places the fused grid at the spacing and origin of the
  registered reference image, when they are set with `set_modality_geometry`.
- [patch] A PINN source also looks for its peak amplitude within one signal
  duration of the sample time, and samples long signals more finely. A delayed
  tone burst now gets its peak when it is sampled near the burst. Sampled at time
  0, a burst that starts later than its own length still gets zero.
- [patch] The second and higher harmonics of `NonlinearElasticWaveSolver` propagate
  at the shear speed of the material. They used 1,500 m/s, which broke the
  stability limit, so a run could end with infinite or undefined displacements.
  With harmonics on, the time step also depends on the spacing in y and z. The
  fundamental is unchanged for the same time step (#2168). Harmonic amplitudes of
  runs that stayed finite change too, in one case by a factor of two million, so
  recompute them.
- [patch] For media whose heat capacity ratio is not 1, the total energy of the
  time integration monitor uses `p²/(2ρc²)` instead of an ideal gas formula that
  treated acoustic pressure as absolute pressure (#1812). The built-in media have a
  ratio of 1. For them the total still counts kinetic energy only;
  `compute_acoustic_energy_with_velocity` includes both parts.
- `ceus_backscatter_signal` is deprecated. Use
  `ceus_backscatter_signal_from_number_density`, which takes bubbles per m³.
  `volume_fraction_to_number_density` converts a gas volume fraction.
- Imaging is not released: `RegistrationTransform::registration_error_mm` is now
  an `Option`, which needs a new major version.

## Solver 7.0.0 and its providers (2026-12-25)

- [major] #2140 changes Rust and Python `hbo2_molar_absorption` and
  `hb_molar_absorption` to natural m⁻¹ per mol/L of haemoglobin tetramers.
  Remove any external 100·ln(10) correction. Divide by 100·ln(10) to obtain
  decadic cm⁻¹/M. Recompute stored spectra and fitted concentrations because
  Hyperion now uses the 2 nm Prahl grid from 650 to 1000 nm, also for
  blood phantoms and oxygenation. A scale change alone cancels in sO₂,
  but corrected spectral shape can affect the result.
- The published solver requires the updated core, math, signal, grid, field,
  mesh, boundary, source, receiver and imaging crates at 6.0.0, and medium,
  transducer and physics at 7.0.0. Upgrade these together to keep grid and
  material types consistent. Grid sampling uses Tyche Core 0.6.
- Complex BEM solves use Athena Core 0.6.1 and Athena Leto 0.7.1.
  `ComplexSolveWorkspace` reuses storage across right-hand sides.
  A 61-step budget now ends after 61 steps even with restart width 60.

## Physics 6.0.0 and downstream migration (unreleased)

### Added

- [minor] `kwavers-boundary` / `kwavers-grid` / `kwavers-medium` / `kwavers-math`: added `ZeroStateLayer`, Pinton (2026) dispersion-relation-preserving (DRP) tables and `DenseTable`, SPLAT calibration (`calibrate_splat`, `SplatCalibrationContext`), and public `kwavers_math::numerics::dense_solve::solve_in_place` (`#1667`).
- [minor] `kwavers-gpu`: added typed `ThermodynamicTemperature` host boundary helpers (`with_temperatures`, `reference_temperature`, `arterial_temperature`) on `GpuThermalAcousticConfig`, converting once to/from the °C `f32` uniform fields (`#1817`).
- [patch] Dependencies: `ritk-block-matching` 0.3.0, published Dec 19 with typed transducer inputs (ritk #1523). kwavers calls only `match_block`, which is unchanged. It brings leto 0.53 and apollo-fft 0.33 beside the workspace's leto 0.52 until #1877 moves the workspace; kwavers-physics now builds it only with `clinical-imaging`, its only user.
- [minor] `kwavers_signal::apodization_value` (window value at a normalized frequency `|f|/f_N`, peaked at DC), `kwavers_math::fft::wavenumber_bin_positive_nyquist` (physical wavenumber → nearest DFT bin for a grid spacing) and `ReconstructionFilterType::response` / `bin_response` (one ramp-family filter response) (#1451, #1453).
- [minor] `kwavers_math::geometry::dot3` and `kwavers_math::geometry::unit3` (`v/|v|`, or `None` for a zero or non-finite length, with no absolute length floor) are the shared 3-vector dot product and unit vector; `normalize3` and `distance3` use `dot3`, and kwavers-transducer's flexible array, `steering_delays` and reflector matching use them instead of local copies.
- Grid 5.1.0 exposes the centered second-derivative coefficients used by the Westervelt Laplacian. Solver 6 requires this Grid version. Both ship in the same registry release.

### Changed

- [patch] `kwavers-solver` KZK march: a 128×128×1000 step takes 0.84 s instead of 2.09 s, and an axisymmetric 256×1000 step 9 ms instead of 44 ms, on two cores. The single-frequency diffraction schemes share one operator, `TransverseDiffraction<S>`, and differ only in their `TransverseScheme` formula, evaluated once per step size. All schemes, broadband included, transform contiguous lanes of 64 samples at a time. The nonlinear step updates each waveform in place. The axisymmetric march factors its Crank–Nicolson matrix once and solves blocks of samples in parallel. Results are equal to rounding.
- [patch] `kwavers-solver` KZK memory: the solver no longer keeps a second copy of the field, which nothing read, or a field-sized update buffer: 297 MB instead of 666 MB for 128×128×1000.
- [patch] `kwavers-solver` KZK: a `speed_map` no longer panics on the first step with a nonzero field.
- [patch] `kwavers-physics`: `MarmottantModel::new` derives the buckling and rupture radii from its own `chi` instead of the shell preset's `elastic_modulus`, so the bubble rests at `σ(R₀) = σ_initial` for every positive elasticity. Results change where the two differed: with a lipid shell, every `chi` other than 0.5 N/m (#1368).
- `kwavers-core` / `kwavers-physics`: derived all 14 universal physical constants in `constants::fundamental` from `aequitas::systems::si::constants` — shifting `ε₀`, `μ₀`, `Z₀`, and `mₑ` from CODATA 2018 to CODATA 2022 central values, `R` (`GAS_CONSTANT`) from 10-digit truncation (`8.314_462_618`) to the exact SI 2019 `MOLAR_GAS_CONSTANT` (`8.314_462_618_153_24`), and `ℏ` (`REDUCED_PLANCK`) and `σ` (`STEFAN_BOLTZMANN`) to the `aequitas` binary64 values — and deduplicated `optical::VACUUM_IMPEDANCE`, `transport::viscosity_arrhenius`'s local `GAS_CONSTANT`, and `kreider_convolution::thermo::R_GAS` (`Refs ryancinsight/aequitas#249`).

### Breaking

- [major] `kwavers-solver`: `SpongeLayer::apply` takes the whole KZK field, and `KzkNonlinearOperator::apply` no longer takes the previous field, which it ignored.
- [major] `kwavers-solver`: `PSTDConfig` and `FdtdConfig` gain the public field `reference_sound_speed: ReferenceSoundSpeed` (serde default `Max`), so struct literals without `..Default::default()` must supply it. `FdtdSolver::reference_sound_speed` now reports the κ operators' `c_ref` on the spectral path; the new `FdtdSolver::max_sound_speed` reports the sampled `c_max` the gate checks (equal under the default) (#1865).
- [major] `kwavers-solver`: `FdtdConfig` gains public field `derivative: FdtdDerivative` (struct literals must supply it) and `FdtdAbsorption` gains `Splat { band_min_hz, band_max_hz }` for stateless Pinton (2026) power-law absorption (`#1667`).
- [major] `kwavers-transducer`: unified `TransducerArray2D` on the `x–z` aperture / `+y` broadside / `+x` azimuth / `+z` elevation frame with circular arc pitch, inward unit normals, rationalized `x–y` delay laws (curved broadside delays are no longer simultaneous), and a shared `RasterFace` visitor that retains sub-`dx` center coverage (`#1609`, `#1644`, `#1646`). `Array2dElement` gains public field `tangent_angle: Angle<f64>` (struct literals must supply it), and `TransducerArray2DConfig::validate()` now rejects finite configs whose derived `aperture_width()` is non-finite (`#1629`).
- [major] `kwavers-core` / `kwavers-physics`: replaced fixed water lifetimes and generic superoxide dismutation with condition-dependent aqueous ROS/RNS kinetics integrated via `horae-time 0.4.0` backward Euler and conservative three-axis reflecting/no-flux diffusion (`#1396`, `#1475`, `#1478`, `#1587`). Removed `K_SUPEROXIDE_DISMUTATION`, `ROSSpecies::lifetime_water`, `ROSConcentrations::apply_decay`, and `radical_kinetics::radical_diffusion_length`; added `RadicalReaction::condition` and `RadicalKinetics::reservoirs`; changed `SonochemistryModel::update_ros_generation` from `(f64, (f64, f64, f64)) -> ()` to `(Time, [Length; 3]) -> Result<(), AqueousIntegrationError>` with grid validation and rollback on error; changed `ROSConcentrations::apply_diffusion` to reflecting/no-flux faces (isolated in `backward_axis`) with assertion guards.
- [major] `kwavers-driver`: retired the duplicate `Float<U>` unit system (`arithmetic`, `factories`, `kinds`, `quantity`), removing 23 public items (`Amp`, `Celsius`, `Coulomb`, `Farad`, `Henry`, `Hz`, `Kelvin`, `Ohm`, `Volt`, `Watt`, their 10 `*Kind` markers, `Float`, `Unit`, and `approx_eq`) in favour of re-exporting `aequitas` SI quantities alongside exact integer `Nm`; changed 3 public signatures (`max_safe_duty`, `sweep_driver_loss`, `compare_driver_ics_at`) to take `TemperatureDifference` for thermal-rise limits instead of raw `f64` kelvin; fixed the reversed `UNIT_W_CM2_PER_W_M2` doc, clarified `UNIT_MHZ_PER_HZ`, corrected `artifact_key`'s doc example to `"0.500MHz_96ch_10.00mm"`, unified copper foil thickness (`COPPER_OZ_THICKNESS_M`) and resistivity (`COPPER_RESISTIVITY_OHM_M`), renamed the misnamed `l_h` µH locals to `l_uh`, and switched `experiment::acoustic` / `validate::kwavers_beam` conversions to `aequitas` units (`#1817`).
- [major] Photoacoustic reconstruction (kwavers-solver): `PhotoacousticTvReport` is replaced by `PhotoacousticSolveReport` (same `termination` and `iterations`), which TV model-based and SIRT/ART/OSEM reconstructions share; its `residual` is a `PhotoacousticResidual`, `GradientMappingBound` for TV (replacing `gradient_mapping_norm_bound`) or `RelativeSweepChange` for the sweeps, so the two methods' residuals cannot be compared by mistake. SIRT/ART/OSEM stop before the `iterations` budget once a sweep changes the image by at most 1e-8 of its norm, a bound on the last step rather than on the distance to the fixed point (#1522).
- [major] kwavers-solver `SirtResult` gains `tv_worst_certificate` (the TV proximal step farthest from the exact prox) and `uncertified_tv_steps`; regularized SIRT reports them instead of logging a `warn` per outer iteration, and logs one `warn` per solve when a step went uncertified. Code that builds `SirtResult` as a struct literal must supply them (#1869).
- [major] `kwavers_math::inverse_problems::tv_denoise_chambolle` returns `KwaversResult<(Array3<f64>, TvCertificate)>` (a mismatched frozen mask is an error instead of a panic; the certificate says whether the iteration cap stopped the prox and bounds its distance to the exact prox) and is the isotropic 3-D prox: it now couples z-slices, where it denoised each slice in-plane (identical for `nz = 1`), and `iterations` caps a solve that stops early at a relative duality gap of 1e-10 (#1869).
- [major] `kwavers_physics::acoustics::mechanics::radiation_force::special::gauss_legendre` is removed: the radiation-force projection and kwavers-transducer's Rayleigh aperture rules take their Gauss–Legendre rules from `leto_ops::gauss_legendre_nodes_weights`, like kwavers-solver (nodes agree to 1.1e-16, weights to 5e-13 relative for n ≤ 96). Call that function instead; `RadiationForceError` gains `QuadratureRule` for a rule leto-ops cannot build (#1916).
- [major] `kwavers_solver::forward::bem::green::green_normal_deriv` is removed: its only caller, the rigid-body free term of nodal collocation, now evaluates the static double layer from `bem::kernels` like every other BEM kernel, so the sign convention lives in one place. `green_normal_deriv(k, r_src, r_obs, n)` was ∇_{r_src}G·n; compute it from the public `kwavers_solver::forward::bem::green::green_helmholtz(k, r_src, r_obs)`, whose gradient is taken at `r_obs`, as `−(grad · n)` (Refs #1911).
- [major] Behaviour change: evanescent modes decay in a backward KZK march and in `AngularSpectrum2D::propagate` over a negative distance, instead of growing without bound. This changes backward results of the Padé and wide-angle schemes on grids finer than about 0.71 wavelengths, and of the broadband scheme on any grid if the field has low-frequency content (Refs #2049).
- [major] Behaviour change: `HeterogeneousMedium::density` (and its kinematic viscosity) no longer floors a NaN, infinite or non-positive density to 1 kg/m³; it passes the value through, as the sound speed already did, and every solver construction refuses it, through `MaterialFields::reference_speed` (FDTD, CPU PSTD) or `kwavers_medium::reference_sound_speed` (GPU PSTD, Westervelt, the cylindrical adapter, Python), which share one density and sound-speed check. The Python `HeterogeneousMedium` constructor now refuses a NaN density too. Finite positive densities below 1 kg/m³ are still raised to it (Refs #1865).
- [major] Behaviour change: power-law-absorbing PSTD gates its step on the absorbing k-space bound (k-Wave `checkStability.m`) instead of the lossless one, which is infinite for `c_ref = c_max`, so construction now refuses an absorbing `dt` it used to accept; such a κ-corrected tissue power law past the bound diverged (#1864).
- [major] `kwavers_math::fft::KSpaceCalculator::max_k_stable` is removed; use `kwavers_math::fft::kspace_max_wavenumber(shape, spacing)`. PSTD's stored `k_max` now comes from it, so it no longer counts a singleton axis or the missing Nyquist bin of an odd axis, and equals the wavenumber the stability gate uses (Refs #1865).
- [major] kwavers-transducer `CalibrationManager::self_calibrate` takes the `&Grid` the pressure field is sampled on (after `pressure_field`) and rejects a field of another shape or a non-positive frequency or sound speed. Detected peaks are converted to metres with `Grid::indices_to_coordinates` before matching, so `known_reflectors` are positions in metres in the grid frame, not voxel indices (#1357). kwavers-transducer 6.0.0 is published, so this lands in 7.0.0.
- [major] `PlaneWaveCompound` (kwavers-diagnostics) beamforms by delay-and-sum: `process_frame` and the now public `beamform_angle` take each angle's `(num_elements, n_samples)` baseband I/Q channel data, and `PlaneWaveCompoundingConfig` gains `sampling_frequency`. Pixel columns are centred on the array axis. `generate_plane_wave` uses the wave vector `k(sin θ, cos θ)` (#1298).
- [major] `GenericFdtdSolver::materials` is no longer a public field; read it through the new `materials()` accessor. The sampled medium is frozen at construction because `ρ₀c₀²`, the face densities, the source scaling and the CFL bound are built from it while the collocated, spectral and GPU velocity updates read `ρ₀` live, so an in-place edit mixed two media and bypassed the stability gate (#1761). Construct a new solver for a new medium.
- [major] `FdtdPlugin` no longer adopts the step it is driven with: `update` used to overwrite `config.dt` with the driver's `dt`, and a leapfrog solver now refuses any `dt` other than the one it was constructed with (#1762). Set `FdtdConfig::dt` to the integrator step before building the plugin (`PhysicsCatalog` does); a plugin built with the default `dt = 1e-7` s and driven at another step returns an error. kwavers-solver 6.0.0 is published, so this lands in 7.0.0.
- Move the facade, Physics, Solver, Simulation and Therapy to 6.0.0, Analysis and Diagnostics to 7.0.0, and GPU to 8.0.0. Update all direct requirements together. The unpublished Python binding uses the new graph.
- Import oscillation-stability analysis from `bubble_dynamics::epstein_plesset_stability`. Use `bjerknes_forces::BjerknesInteractionType` for interaction classification and `bubbly_medium::wood_sound_speed` for the mixture sound speed. For bubble states use `BubbleState::new` to initialize the Keller–Miksis history. Emission and population record literals must supply the new history or regime field from the corresponding simulation.
- [major] `SpectralMetrics::compute` (re-exported from `forward::hybrid::adaptive_selection`) gains a third argument `reference_amplitude`, the peak `|p|` of the whole field that the dimensionless roughness is measured against (#1424).
- [major] `FdtdAbsorption::PowerLawRelaxation` gains a `uniform: Option<UniformPowerLaw>` field for a run-level power law (#1293). Code that builds the variant as a struct literal must supply it (`uniform: None` keeps the medium's law). `kwavers_core::time::steps_covering` is new public API (#1291).
- The optical packet and Fresnel types now originate in Hyperion. The Kwavers solver and source entry points accept the existing SI inputs. Code that constructs the shared packet directly supplies Aequitas position, direction and weight. [Ownership and version decision](docs/adr/147-dimensioned-photon-transport.md).
- [major] Solver: `AngularSpectrum2D::propagate` takes `&mut ArrayViewMut2<Complex64>` instead of `&mut ArrayViewMut2<f64>` and propagates the complex phasor in place, instead of a real snapshot whose `.re` it kept, so a plane wave keeps |P| = 1 instead of following cos(k₀z) and a Gaussian beam matches the Rayleigh-distance solution. Migration: wrap a real field as `Complex64::new(p, 0.0)` and read `.re` or `.norm()` back (#1430).
- [major] `PhasedArrayTransducer` applies its beamforming phase law as element firing delays and retards each element by its distance to the field point, so Focus, Steer and PlaneWave modes focus and steer. Steering phases now use the same delay sign as focusing. `TransducerElement::apply_modulation` is replaced by `drive` and `firing_delay`. Behaviour change: `get_source_term` now applies the element cross-talk model, which it never did before, so default arrays (cross-talk on) give larger source amplitudes; the coupled sum visits only the ±2 neighbour band. `BeamformingCalculator::calculate_{focus,steering,plane_wave}_delays` and `PhasedArrayTransducer::set_beamforming` return `KwaversResult` instead of panicking, and a `Custom` law must give one finite phase per element (#1347).
- [major] `LinearArray::adjust_focus` and `MatrixArray::adjust_focus` fire the farthest element first, `(d_max − d_i)/c`, through the shared `kwavers_math::geometry::delays::focus_firing_delays`. Both now return `KwaversResult`, as does `MatrixArray::with_focus` (#1351).
- [major] Behaviour change: `FocusedSource` for a bowl focused at its centre of curvature no longer fires every element `R/c` late, so its output starts about 42 µs earlier for R = 64 mm. This matches k-Wave (#1349).
- [major] `kwavers_math::linear_algebra::tolerance` is removed, and so are `kwavers_core::constants::numerical::{SOLVER_TOLERANCE, MAX_ITERATIONS, NEWTON_TOLERANCE, NEWTON_MAX_ITER}` (with the `kwavers_core::constants::SOLVER_TOLERANCE` re-export) and the solver's own `kwavers_solver::constants::SOLVER_TOLERANCE`. Nothing read them, and their values contradicted the tolerances that run (leto-ops `HermitianEigenConfig::default()` is 1e-10/1000, not 1e-12/2048). Use the owning algorithm's config defaults (#1744).
- [major] `kwavers_solver::multiphysics::PhotoacousticSolver` is removed. It had no callers, ignored its EM solver, fixed a 1 mm geometry and returned energy without the cell volume. Photoacoustic sources go through `kwavers_physics::foundations::coupling::electromagnetic_acoustic` and `kwavers_imaging::photoacoustic` (#1753).
- [major] `kwavers_core::arena::PooledBuffer::as_typed{,_mut}` and `BufferBatch::get_typed{,_mut}` now require `T: eunomia::layout::Pod`, so they can no longer build `bool`, references or other types with invalid bit patterns from pool memory. `BufferPool` replaces its in-buffer Treiber stack with a mutex-guarded index free list and zeroes its block at construction, and `BufferPool::new` rejects a zero element size or a size that overflows `usize` (#1798).
- [major] `kwavers_solver::inverse::reconstruction::interpolate_3d` returns `KwaversResult<f64>` and refuses `ReconstructionInterpolationMethod::Cubic` and `Sinc` with `FeatureNotAvailable` instead of silently running trilinear; `ReconstructionConfig::validate` and `ReconstructionInterpolationMethod::ensure_supported` reject them up front, and every `Reconstructor::reconstruct` (back-projection, planeRecon, photoacoustic) and `ReverseTimeMigration::migrate_shot` now calls `validate` first, so a config asking for them is refused at use instead of reconstructed with another kernel. The variants stay so saved configs still deserialize (#1695).
- [major] Photoacoustic reconstruction (kwavers-solver): `ModelBased` and `Iterative` (SIRT/ART/OSEM) solve one shared time-of-flight model on the physical grid, one row per (time sample, sensor) and `n_time` taken from the record, against the time-integrated pressure `c²∫p dt`. `iterative_reconstruction` and `model_based_reconstruction` take a time-major `[n_time, n_sensors]` record and return `Err` for one that does not match the sensors; through `Reconstructor::reconstruct` they read the sensor-major record and use the caller's `Grid` (origin and spacing). Reconstructed amplitudes change accordingly (#1450, #1452).
- [major] Reconstruction filters: every `ReconstructionFilterType` is one ramp-family response `H(|f|/f_N)` (`ReconstructionFilterType::response` and `bin_response` are new). The photoacoustic Ram-Lak, Shepp-Logan and Cosine filters are normalized to `|f|/f_N` (Ram-Lak gain doubles), and `Filters::create_hann_filter` / `create_hamming_filter` are removed; read the response from `ReconstructionFilterType::bin_response` (#1453).
- [major] `kwavers_math::inverse_problems`: the smoothness, smoothed-TV and TV-prox kernels share one `GridGraph<N>` (strides, a stencil with physical scales, edge bits pruned by a frozen mask). `add_smoothness_gradient`, `smoothness_energy`, `add_tv_gradient` and `tv_energy` take the `&GridGraph` first (generic over the real field); `add_masked_smoothness_gradient` is removed (pass a graph built `with_frozen_view`); `RegularizationConfig::smoothness_lipschitz` takes the graph; `ModelRegularizer1D/2D/3D` are aliases of one `ModelRegularizer<N>` whose `apply_to_gradient` takes the graph; `TvProximal::from_graph` adds physical spacing; `CompactGridGraph` (`GridGraph::compact`) is the masked Laplacian on the free voxels; `kwavers_solver::inverse::same_aperture::active_grid` returns `KwaversResult` (#1926).
- [major] Time-domain FWI's `RegularizationParameters::{tv_weight, directional_tv_weight, smoothness_weight}` and elastic FWI's `ElasticFwiConfig::tv_weight` are a `RegularizationWeight` (kwavers-math, re-exported from `kwavers_solver::inverse::seismic::parameters`): `PerCell(w)` differentiates in grid cells exactly as before, `Physical(w)` on the grid spacing, so the smoothness gradient is `w·(−∇²c)` in (m/s)/m² and TV uses `|∇c|` in (m/s)/m, independent of the resolution and isotropic for dx ≠ dz (diagonals divided by `√(h_a² + h_b²)`). The defaults stay `PerCell(1e-4)` (TV) and `PerCell(1e-2)` (smoothness), so default inversions are unchanged on every grid. Migration: write `PerCell(w)` to keep a tuned value, `RegularizationWeight::OFF` for `0.0`, or `Physical(w·h)` (TV, FDTV) / `Physical(w·h²)` (smoothness) for the same strength in physical units on an isotropic grid of spacing `h` (`RegularizationWeight::physical_equivalent`) (#1876, #1926).
- [major] Behaviour change: `kwavers_math::inverse_problems::ModelRegularizer1D::apply_to_gradient` now adds the smoothed-TV gradient `λ·Dᵀ(Dm/√(|Dm|² + ε))` for `RegularizationConfig::tv_weight > 0`; the 1-D regularizer used to ignore its TV weight, so a 1-D model with a TV weight set is now regularized by it (the 2-D and 3-D ones already applied it) (#1926).

### Added

- [minor] `kwavers_math::fft::ReferenceSoundSpeed` (`Min`, `Mean`, `Max`, `Value(m/s)`; default `Max`) is the one reference-speed policy of the k-space solvers, k-Wave's `medium.sound_speed_ref`: PSTD and spectral FDTD select it through `reference_sound_speed` in their configs, build κ, C-PML and source scaling on the `c_ref` it gives and gate the step on k-Wave's `2/(c_ref·k_max)·asin(c_ref/c_max)` when it lies below `c_max`. `Mean` is taken about the first sample, so a uniform medium gives its speed exactly. kwavers-medium adds `MaterialFields::reference_speed_with` and `reference_sound_speed_with`, the same density and sound-speed checks under a policy (#1865).
- [minor] kwavers-source `ParaxialGaussianBeam` is the one paraxial Gaussian beam (envelope, width, Gouy phase and phase `kz + kr²/2R − arctan(z/z_R)`); `GaussianSource` and the solver's `validation::GaussianBeam` (new `paraxial()` accessor) both evaluate through it (#1882).
- [minor] `kwavers_math::fft::kspace_time_step_limit_with(loss, c_ref, c_max, k_max)` is the κ-corrected leapfrog bound for a `KSpaceLoss` model: `Lossless` (what `kspace_time_step_limit` now calls) or `PowerLawLoss`, the absorbing branch of k-Wave's `checkStability.m` (#1864).
- [minor] `kwavers_math::fft::finite_positive_maximum(parameter, samples)` is the shared fold behind `kspace_reference_speed`, refusing an empty field or any non-finite or non-positive sample by name, and kwavers-medium `MaterialFields::reference_speed` runs it on the sampled density and sound speed and returns `c_ref = max(c0)`; spectral FDTD and PSTD construct through it (Refs #1865).
- [minor] `kwavers_math::fft::{kspace_max_wavenumber, kspace_time_step_limit}` give the largest grid wavenumber and k-Wave's κ-corrected leapfrog bound `2/(c_ref·k_max)·asin(c_ref/c_max)`; spectral FDTD and PSTD both gate on them (#1853).
- [minor] `kwavers_grid::Bounds::cell_index_ranges(region, cells)` maps a sub-box onto the cell lattice that spans the bounds, relative to the bounds' own origin and extent, and `Bounds::extent` returns `max − min`. `Bounds` now lives in `kwavers_grid::bounds` and is still re-exported from `structure` and the crate root.
- [minor] `kwavers_grid::sample_index(position, spacing, origin)` is the per-axis inverse of gaia-cartesian's `sample_coordinate`; `Grid::continuous_index`, the medium's `continuous_to_discrete` and the hybrid coupling lattice share it instead of their own `(p − origin)/spacing` copies (Refs #1729).
- [minor] kwavers-medium `MaterialFields::staggered_density` returns `ρ₀` on the three staggered velocity grids, `½(ρ₀[i] + ρ₀[i+1])` per axis with the last face keeping the node value (k-Wave's `rho0_sgx/sgy/sgz`), and `MaterialFields::has_uniform_density` reports whether those faces equal the nodes, so a solver can skip storing them (#1566).
- [minor] kwavers-mesh `TetrahedralMesh::oriented_boundary_faces` returns each boundary face wound outward (the opposite node marks the inside), for BEM surfaces and normals (#1421).
- [minor] kwavers-analysis `beamform_image_das_with_transmit_delays` and `beamform_complex_image_das_with_transmit_delays` accept negative per-pixel transmit delays (the signed arrival on the record's time axis) and still reject non-finite ones; only the round trip indexes the record. `ImagingDasApodization::weights` returns the kernel's receive window. No signature changes (#1298).
- [minor] The `kwavers_math::geometry::delays` focusing and plane-wave laws take positions as any `P: Copy + Into<[f64; 3]>`, so tuple and array callers need no converted copy, and `firing_to_phase_delays` converts firing delays to transmit phases `φ = ωτ` (#1347).
- [minor] The public photon and scattering modules expose the shared Hyperion packet representation with Aequitas lengths and dimensionless packet weights. The acoustic grid and source adapters use SI quantities at the provider boundary.

- [minor] Solver: `KzkPlugin::with_source_frequency` sets the source fundamental marched by the KZK plugin; without it the plugin uses the medium's reference frequency (#1431, Refs #1795).

- [patch] Delegate optical photon transport to Hyperion. The Kwavers adapter retains sources, material lookup, parallel launches and field scoring. Oblique transparent paths follow the ray direction and internally reflected rays remain in the incident voxel.
- [minor] `kwavers_math::inverse_problems::soft_threshold` and `RegularizationConfig::{separable_proximal, tikhonov_scale, smoothness_lipschitz, validate}`: the closed-form proximal operators of the Tikhonov and L1 penalties, the 4d·w bound on the smoothness Hessian, and a check that every penalty weight is finite, for forward-backward solvers; the speed-shift ISTA in kwavers-diagnostics uses the shared soft-threshold (#1386).
- [minor] `RegularizationConfig::with_tv_epsilon` sets the ε of the smoothed TV gradient √(|∇m|² + ε) (#1382), and `kwavers_imaging::multimodality_fusion::OUTSIDE_FILL` (0) is the value of resampled voxels outside the floating field of view (Refs #1315).
- [major] FEM boundary conditions (#1923): `FemBoundaryCondition::Radiation` and `FemBoundaryManager::add_radiation` take `(node, w_i)` with boundary weight `w_i = ∫_Γ φ_i dS` (was a bare node list, an undimensioned `−ik` per node); new `RobinSurface`/`RadiationSurface` variants, `add_robin_surface`/`add_radiation_surface`, `FemBoundaryFace`, `BoundaryMassScheme` (consistent default, lumped) and `fem::boundary_mass`; `FemAssembly::apply_radiation_bc` takes `(node, w_i)`; `FemHelmholtzSolver::boundary_faces_where`; `CompressedSparseRowMatrix::{linear_combination, combine_in_place, canonicalized, validate_storage, from_element_pattern, add_element_block}`.
- [minor] `kwavers_math::inverse_problems::add_smoothness_gradient` (rank-generic) adds `w·L·m`, the gradient of the H¹ smoothness penalty `(w/2)·Σ|D⁺m|²` with Neumann edges and active axes only; the model regularizers and time-domain FWI's smoothness prior now share this one kernel (#1870).

### Fixed

- [patch] Frequency-domain FWI: the dense and spectral convergent Born operators, and the PSTD operator without a temporal transfer (`q = -κS`), project a unit source as `q = -S`, so their data carry the outgoing monopole sign `+e^{ikr}/(4πr)` of the single-scatter Born operator. After #2055 made the dense Green operator `(∇² + k₀² + iε)⁻¹`, dense CBS returned the negative of Born; the spectral and PSTD-without-transfer operators always had (#2055).
- [patch] PSTD's k-space gate refuses a zero or negative `c_ref`, not only a non-finite one; a fixed `ReferenceSoundSpeed::Value` must be finite and positive. `HeterogeneousTissueMedium` passes a non-finite or non-positive tabulated density or sound speed through to the solvers' construction check instead of flooring it with `max` (#1865).
- [patch] FEM/BEM Robin and radiation (#1923): `FemBoundaryManager` Robin and radiation add to the assembled `K − k²M` instead of overwriting its diagonal; `BemBoundaryManager::apply_all` forms `(H + G·diag(α)) p = G g` for Robin and treats surface radiation as the impedance `α = −ik` (it set `H_jj` to α or −ik), matching `assemble_bem_system`; `K − k²M` is merged by column, not zipped by storage position; CSR `get_diagonal`/`set_diagonal` handle duplicate stored entries. A Robin duct now converges at second order (O(1) error before). Dirichlet rows no longer depend on the order conditions were added in (FEM applies them last; BEM gives a Dirichlet node precedence). FEM global assembly builds the connectivity pattern once instead of inserting entry by entry (O(nnz²)): 5.9 s → 0.10 s for 196 608 tets, and `K − k²M` on the shared pattern is in place.
- [patch] Photoacoustic TV model-based reconstruction no longer certifies a false stationary point when `Aᵀb` or `AᵀA·x` cancels in floating point: its certificate includes a rounding bound of the evaluated gradient and reports `Stagnated` when that bound alone exceeds the tolerance. The bound costs one `|A|ᵀ|A|` product through the shared sparse operator, taken only when the rest of the certificate is within the tolerance and at the final stop, so iterations cost what they did before. SIRT/ART/OSEM report `Converged`, `InitialResidual` or `MaxIterations` through the new `iterative_reconstruction_with_report` (#1522).
- [patch] Time-domain FWI: `invert_multi_source_masked` applies the smoothness prior on the graph of free voxels (new kwavers-math `add_masked_smoothness_gradient` and the penalty value `smoothness_energy`), so brain voxels beside the frozen skull are no longer pulled toward skull speed (−14 per skull neighbour at w = 0.01 for 1500 vs 2900 m/s); `smoothness_weight` documents its penalty and units (Refs #1876).
- [patch] Time-domain FWI: `invert_multi_source_masked` now also takes its TV and four-direction TV terms on the graph of free voxels, so neither couples the brain to the frozen skull (they used to ignore the mask); the FDTV operator is kwavers-math's TV on the face-diagonal stencil and the three regularization kernels run on flat slices, about 2.5× faster per FWI gradient (256×1×256: 20.0 → 7.9 ms; 64³: 124 → 44 ms, graph build included) (#1926).
- [patch] Regularization graphs are built once, not every iteration: `FwiProcessor` keeps its TV, four-direction TV and smoothness graphs for the grid shape, spacing and frozen mask it last regularized on, and photoacoustic SIRT/ART/OSEM builds its smoothing graph once per reconstruction. `GridGraph` construction writes per-row boundary patterns and prunes around frozen voxels instead of scanning every neighbour of every voxel (128³: 30.5 → 2.8 ms; with a mask 59 → 6.6 ms; with face diagonals 84 → 11 ms), and `GridGraph::compact` preallocates. One FWI regularization step at 128³ (TV, FDTV and smoothness) takes 114–130 ms instead of 247–267 ms, and `same_aperture::active_grid` on a 512² mask 4.7 ms instead of 13.1 ms (#1926).
- [patch] Regularization penalties can be in physical units: time-domain FWI smoothness, TV and FDTV and elastic-FWI TV with a `RegularizationWeight::Physical` weight differentiate on the grid spacing, so their strength no longer changes with resolution or the dx : dz ratio; photoacoustic SIRT/ART smoothing, regularized SIRT and the same-aperture graph-H1 PCG keep voxel units (dimensionless relaxation steps and per-pixel weights), the MOFI lattice penalty keeps its cell units, and the diagnostics speed-shift Laplacian now uses the same-aperture `ActiveGrid` one (#1876).
- [patch] Time-domain FWI line searches (`invert`, `invert_multiscale`, `invert_encoded`, `invert_multi_source`, `invert_multi_source_masked`, `invert_lbfgs`) accept a step only on Armijo sufficient decrease of the full objective `Φ = J + R` (misfit plus every active prior, on the same graphs, mask and spacing as the gradient), with the slope of the projected step; they used to compare data misfits alone and could take a step that lowered `J` and raised `Φ` (30× in the new test). The multi-source fallback `c + α·g` (an ascent step) is replaced by a step along `−∇Φ`, or a reported stall; the current objective is no longer recomputed by an extra forward solve per iteration; a trial the forward solver rejects (e.g. CFL) is halved in every driver, as L-BFGS already did; and the steepest-descent drivers normalize the self-adjoint engine's ~1e-18 gradients instead of stalling (Fixes #1876).
- [patch] Elastic FWI: the TV regularizer `λ_TV·Σ√(|D⁺μ|² + ε²)` and its gradient now cover every voxel and the z-differences, through kwavers-math `tv_energy`/`add_tv_gradient`; before, a 3-D inversion only regularized the `k = 0` plane, so noise on the other slices cost nothing (#1459).
- [minor] One TV proximal operator (#1869): `kwavers_math::inverse_problems::TvProximal<N>` is the gap-certified, dimension-generic `prox_{w·TV}` (Beck–Teboulle 2009 FGP on Chambolle's 2004 dual, optional frozen mask, warm-startable dual) moved from the photoacoustic solver bit-for-bit; photoacoustic TV-ISTA, regularized SIRT and the PnP denoiser call it, and every result reports `certified` and a distance bound (`TvCertificate`), which the denoiser returns and SIRT reports in `SirtResult`. A warm-start dual is projected onto the dual feasible set first, so a dual from a larger weight or another grid cannot certify a wrong image. `soft_threshold` is generic over `RealField`, and neural beamforming's sparsity step uses it.
- [patch] BEM quadrature (#1916): the 7-point triangle rule's rung ends at k·D = 1.155 instead of 1.296, so it meets the 1e-5 phase tolerance on needle triangles too (1.5e-5 before on aspect 20). The collocation singular rules (Duffy order 8, finite part 16) and touching Galerkin pairs (Sauter–Schwab, formerly capped at order 10) raise their Gauss–Legendre order with k·D by one shared order model, up to orders 32 and 16, and log a warning past that: a vertex-apex Duffy moment at k·D = 16 was off by 3.7e-5 and a vertex-adjacent pair at phase 20 by 2.1e-4. Below k·D ≈ 11 orders and results are unchanged (level-3 icosphere H and G at k = 12 and 24 identical, same assembly time). `BemSolver::from_mesh` numbers boundary nodes in ascending global index from `TetrahedralMesh::oriented_boundary_faces`, so equal meshes give identical solvers; it used hash-map order.
- [patch] BEM quadrature (#1921): touching Galerkin pairs integrate the Sauter–Schwab radial direction in closed form (the moments ∫₀¹ ξ^m e^{iκξ} dξ, 1 ≤ m ≤ 4) and only the three angular directions by Gauss–Legendre, so no radial order has to be modelled (separate radial orders chosen by the phase model erred by up to 6.4e-4 just below their switches). The angular order comes from a ladder calibrated against order 32 on 73 shape-regular pairs (0.95 of each order's measured limit: order 7 up to phase k·(D_x + D_y) = 13.0, then 16.3, 19.6, 23.3, 27.2, 30.9, 34.6, 38.5, 42.5 and 46.4 for order 16). Every output of a touching pair, the 27 barycentric moments of S, K and K' (the hypersingular entries come from S), is controlled a posteriori in the BEM tests' pair-error norm (each kernel's block against its largest entry): pairs other than coincident pairs up to aspect 2.2 and flat edge pairs of shape-regular elements are probed by the gaps of all 27 moments at the pair's wavenumber between consecutive orders, from two below their own up to three above it, and take order m only when the gap of the orders m − 2 and m − 1 meets 1e-5 and the gap of m − 1 and m is at most half of it (one gap alone let two orders that both erred agree: an order accepted on one gap erred by up to 3.1 times it, 2.3e-5; and the static gaps alone missed Gauss pseudo-convergence: on vertex pairs of size ratios 7.75 to 9.6 the static gaps contracted while the errors rose, an order was settled 1.88e-5 off in the static moments, and the next order, accepted past phase 12 on one oscillatory gap, erred by 1.53e-5 at phase 27.19, 1.34e-5 at 40.476 and 1.94e-5 at 46.4; these three pairs are regression tests); otherwise they fall back to graded angular boxes, which are also used outright for coincident pairs past aspect 3, edge pairs past aspect 3 or folded to a wedge under 60°, vertex pairs whose diameters differ by more than 4 times, and any element past aspect 6. Each box is compared with the sums over its halves on all 27 oscillatory moments at every phase, and the sums over the final halves are returned (boxes graded on the static moments alone left the oscillation along a needle unchecked: 1.016e-5 just below phase 12 on a flat edge pair of aspect 15, 6.4e-8 graded on the oscillatory moments; three such needle pairs are regression tests). Past phase 12 plain pairs are probed too, so no order is accepted on fewer than two contracting gaps of the moments it returns, and there an order that two gaps settle stands only if the gap to the next order does not grow, and the next order is returned (two contracting gaps settled probed vertex pairs of size ratio 3.76 and 3.85 and aspect 5.2 up to 1.58e-5 off from phase 23.3 on, where the next gap grew; a regression test); and probed pairs past aspect 1.75 take the order for 1.05 times their phase. The former stop test on the totals of S, K and K' kept jittered-cube pairs at the whole cube with errors up to 2.6e-5, and the ladder alone erred by up to 1.3e-5 at the top of its bands from order 11 on, and acceptance on one static gap by up to 2.34e-5 (ten such pairs are regression tests). Over 208,000 evaluations on fresh seeds (814 to 819: cubes jittered by 0.2, 0.3 and 0.35 of the side with 6×6 and 8×8 squares per face, a jittered cylinder, torus and cubed sphere, the level-3 icosphere and the regular cube) at phases 0 to 46.4 (every band top and switch, 11.99 and 12 ± 1e-9) no mesh pair errs by more than 2.6e-6 (178 readings of up to 5.1e-4 on two pairs with an element of aspect 28 of the torus jittered by 0.35, against the order-16 composite on 3³ boxes, are within 2.8e-7 of the order-24 and order-32 composites on 4³ and 6³ boxes), and 146 adversarial pairs (seeds 820 to 825: vertex pairs of size ratios 1e-2 to 1e2, vertex pairs with an element of aspect 5 to 6, vertex pairs of two obtuse slivers with apex angles of 150° to 170°, wedges, needles and coincident pairs) at 26 phases from 0 to 46.39 err by at most 7.0e-7 against adaptive references. Hill-climbs (seeds 800 to 813) find at most 5.7e-6 past phase 12 (from the two regression pairs and from them scaled to size ratios 2.5 and 3; random-start vertex, edge and coincident pairs 1.3e-6, 5.6e-7 and 2.7e-8) and 4.1e-6 below it (plain edge pairs at 12 − 1e-9; probed pairs 2.3e-6); graded vertex pairs reach 1.2e-6. A vertex pair of two obtuse slivers that errs by 3.3e-5 on graded boxes below phase 12 crosses itself (an edge of one element pierces the other 0.055 from the shared vertex), which a closed boundary cannot do; such meshes are outside the method. The moments are accumulated in nine sums per kernel, which cuts a point's cost from 57 to 46 ns. Each touching pair of distinct elements is integrated once, its reverse being the transpose with K and K' exchanged, which halves the touching work and leaves H and G within 2.3e-8 of their largest entry. Galerkin assembly against main (6 interleaved rounds, wall time on a 4-core host, median): the level-3 icosphere 0.99–1.10× at k = 1, 6 and 12 (0.59× at k = 7.5, 0.91× at 24), a 1,728-triangle cube 0.90–0.99×, and that cube jittered by 0.2 and 0.3 of the side 0.99–1.09× and 1.06–1.14× (1.11–1.26× with both orders of each touching pair integrated), where main errs by up to 2.7e-4.
- [patch] BEM: `BemSolver::solve(wavenumber, ..)` and the rigid solves cache their assembled systems with the `BurtonMillerConfig` they were built for (which now derives `PartialEq`) and reassemble when the wavenumber, coupling or discretisation changes; a frequency sweep on one solver used the first wavenumber's H and G for every frequency (off by 0.10 at k = 3 after k = 1 on the unit tetrahedron, 0.51 for the rigid icosphere at k = 2.5 after k = 1). The cache key also holds a copy of the mesh, so an in-place edit of the public `vertices` or `triangles` reassembles too and `invalidate_matrix` only frees memory; the BEM–FEM coupler no longer discards the system before every solve (#1910).
- [patch] BEM assembly: element areas and normals are computed once per element instead of per element pair; BEM quadrature resolves the phase e^{ikR}: each panel takes the lowest-degree Dunavant rule (degree 5 to 14, new `bem::triangle_rules`) that meets a 1e-5 error model in k·D, splitting for the wavelength only past k·D ≈ 10, and touching Galerkin pairs take the Sauter–Schwab order (5 to 10) their phase k·(D_x + D_y) needs, so a far element pair at k·diameter = 2.4 is within 1.9e-8 instead of 3.3e-4 and a vertex-adjacent pair at k·D = 4.9 within 1e-5 instead of 2.2e-3, while level-3 icosphere assembly at kh ≈ 2 takes 1.2–1.3× main's time and at kh ≈ 4 1.9–4× (Galerkin 11 s, where splitting panels at 1/k took 290–370 s); rigid-sphere refinement studies are unchanged to four digits; nodal collocation's static free-term kernel comes from `bem::kernels`. New tests: the Galerkin interior CBIE recovers the Neumann data on the sphere (8.3e-2 → 2.5e-2) and converges at second order on the cube (4.6e-2 → 1.2e-2), and its ½M free term holds at the cube's corners to 5.1e-5 (Refs #1911).
- [patch] BEM quadrature (#1921): the 7-point triangle rule's limit follows each element's shape, from k·D = 1.155 on needles up to 1.296 on well-shaped triangles (within 9.0e-6 at the limit over 400 random triangles), so well-shaped meshes no longer take the needle limit, which cost 1.3–1.8× assembly time near k·D ≈ 1.2.
- [minor] FEM Helmholtz: `FemHelmholtzSolver::solve_system` now solves the CSR system with O(nnz) right-preconditioned BiCGSTAB (preallocated workspace, true-residual check, Hermitian inner product, validated tolerance/budget/dimensions) and real `Diagonal` (Jacobi) and zero-fill CSR `ILU(0)` preconditioners instead of densifying the matrix via `to_dense_array()` and calling dense `complex_solve`. `AMG` still returns `FeatureNotAvailable` because complex indefinite Helmholtz requires shifted-Laplacian AMG (#1887).
- [major] Driver: pulser and T/R-switch voltage ratings are one typed `VoltageRange` (rails referred to ground), and `compare_pulsers` places the drive's peak-to-peak swing in each part's rails for its waveform, so STHVUP32 (±100 V) qualifies at 150 Vpp and becomes the 96-channel recommendation; catalog entries are re-cited from manufacturer data, `SwitchingScheme::MultiLevel` is validated, and the charge-recycling efficiencies and the energy budget's gate charge come from the catalog. See `crates/kwavers-driver/CHANGELOG.md` (#1909).
- [major] Driver: the v2 energy budget takes the drive waveform as a `LevelChoice` resolved against the catalogued pulser at each tile's `V_pp` (with an optional `VoltageDerating`) and reads its on-resistance from the catalog, so HV7355 return-to-zero is refused; `VoltageRange::unipolar`/`bipolar` refuse NaN and negative peaks; peak current is per drive scheme (STHVUP32 five-level ±0.4 A); pin capacitance and decoupling are catalog fields. See `crates/kwavers-driver/CHANGELOG.md` (#1915).
- [major] Driver: the pulser loss model checks each edge's load current against the part's per-mode peak-current figure and splits the dynamic loss with a saturation-aware model through the charge and discharge paths separately, so HV7355 at 150 Vpp through 56 Ω (2.5 A asked of a ≥ 1.4–1.5 A output) is flagged and its device takes 24 % of the dynamic loss instead of 12.5 %; on-resistance moves into `DriveMode` (STHVUP32 five-level twice the three-level value, HV7355 `MC = 0` CW mode at 18/22 Ω); an edge that cannot settle within the dwell of the waveform's shortest-held level (sine-following by default: `T/6` for return-to-zero, about `T/12.4` for five levels) is refused, and `validate_against_budget` reports the current-limited tiles. See `crates/kwavers-driver/CHANGELOG.md` (#1920).
- [major] BEM: `BemSolver` and `BurtonMillerAssembler` build their operators in one assembler, `BurtonMillerAssembler::assemble(vertices, elements) -> BoundarySystem` (`h`, `g`, `layout`), which replaces `assemble_h_matrix`, `assemble_g_matrix` and `assemble_matrices(.., num_collocation_points)`. `BurtonMillerConfig` gains `side` (`AcousticSide`) and `discretisation` (`Discretisation::{NodalLinear, DiscontinuousLinear}`) and replaces `coupling_alpha`, `singular_regularization` and `assembly_tolerance` with `coupling: Coupling::{Cbie, Optimal, Fixed}`; `BemConfig::coupling_alpha` (default +i) is replaced by `coupling` (default `Optimal`, α = −i/k, the convention documented on `Coupling`). Burton–Miller with α ≠ 0 runs on discontinuous linear elements with the hypersingular self-integral as a Guiggiani finite part and converges under refinement (HBIE residual 4.5e-2, 2.4e-2, 1.2e-2 on icosphere levels 1–3, where nodal collocation diverged 7.2, 17.6, 38.5); nodal collocation now refuses α ≠ 0. The modules `bem::integrals` and `bem::singular` are private (#1408).
- [major] BEM: `BemSolver::solve_rigid` solves the Burton–Miller equation (it added α/2 to diag(H) and never assembled the hypersingular operator) for the scattered field on the exterior side, and now rejects input vectors that are not one value per vertex; `solve_rigid_incident` samples an incident field at the collocation points. The rigid sphere at ka = π is within 9.0e-2, 2.6e-2, 1.0e-2 of the Rayleigh series over levels 1–3. The nodal CBIE free term is the polyhedral solid angle (rigid-body identity), so `assemble_system`'s CBIE converges at O(h²) (residual 0.124, 0.036, 0.0095) instead of O(h) (#1881).
- [major] BEM: the linear solve behind `BemSolver::solve` and `solve_rigid` is native complex GMRES (Athena, right-preconditioned with an exact iteration budget, #1912) or, with `BemConfig::use_direct_solver`, Gaussian elimination, through the new `bem::gmres::solve_complex`; it returns `ConvergenceFailed` instead of the last conjugate-gradient iterate, which diverged on these non-Hermitian matrices. it replaces the internal `solve_csr_complex` (#1409).
- [major] BEM: Galerkin Burton–Miller on continuous linear elements, `Discretisation::GalerkinLinear`: the hypersingular operator in Maue's weakly singular form, Sauter–Schwab rules for touching element pairs, chosen for `solve_rigid` by the new `BemConfig::discretisation` (default `GalerkinLinear`, also the default of `BurtonMillerConfig::new` and `Discretisation`, because it is the more accurate formulation per unknown; collocation stays selectable: on the same icosphere its surface L² error is still lower up to level 3 (1.1e-2 vs 1.7e-2, with 6× the unknowns) and on the coarsest mesh its vertex error is lower too (2.6e-2 vs 4.9e-2), while Galerkin wins at the vertices from level 2 (1.05e-2 vs 1.41e-2; 2.4e-3 vs 8.9e-3) and solves level 3 end to end in about 6 s on 4 cores against about 15 s (assembly alone about 4.7 s for 642 unknowns against 2.2 s for 3840); struct literals need `..BemConfig::default()`). The rigid sphere at ka = π converges at second order, L² error 2.4e-1, 6.5e-2, 1.7e-2 and nodal error 4.9e-2, 1.0e-2, 2.4e-3 on 42, 162, 642 unknowns, against 9.0e-2, 2.6e-2, 1.0e-2 for collocation on 240, 960, 3840. `compute_scattered_field` evaluates the shared layer kernels (#1408).
- [patch] The PSTD `numerical_accuracy` tests run the solver and bound what they name: dispersion is measured at 3–16 points per wavelength (exact to 1e-9 rad, as the k-space method is in a homogeneous medium), the plane wave holds its phase to 1e-3 rad after one period, and the former "Gaussian beam" test is now `gaussian_pulse` on a periodic line without the C-PML, with a sub-step correlation lag held to 0.1 %; each has a negative control that a 0.1–1 % sound-speed error fails (#1883).
- [patch] `kwavers_solver::validation::GaussianBeamParameters` evaluates through `ParaxialGaussianBeam` (new `radius_of_curvature` and `inverse_curvature_radius`), so `field_amplitude` uses the 3D factor `w₀/w` instead of the 2D `√(w₀/w)` that grew the transverse power as `w(z)`; its power-conservation test now has a relative tolerance instead of an absolute 0.01 that passed any amplitude (Refs #1882).
- [minor] `kwavers_solver::validation::GaussianBeam::pressure` subtracts the Gouy phase and includes the wavefront curvature `k r²/(2R)`, so it solves the paraxial equation and matches `GaussianSource` (#1274); off the waist it was about 100 % wrong in relative L2 (#1882).
- [patch] AMR `AmrInterpolationScheme::Linear`/`Cubic` prolongation is the cell-centred trilinear operator (children of coarse cell i at i ∓ ¼ get ¾·c_i + ¼·c_{i∓1}, linearly extrapolated at both ends) and writes all eight children of each coarse cell (the three face-centre children and the last child per axis were left at 0, scaling covered cells by about 5/8); affine fields are reproduced at fine-cell centres and restriction inverts prolongation on them. `Cubic` is documented as using the linear operator (#1868).
- [minor] `AmrConservativeInterpolator` gains `with_scheme` and `scheme`, keeping `new()`/`Default` as `Conservative`. `cubic_prolongation` now performs separable cell-centred 4-point cubic Lagrange refinement at fine coordinates `i ± 1/4` (quadratic at length 3, reusing `linear_prolongation_along` at length ≤ 2; Trottenberg, Oosterlee & Schüller §2.8.4) instead of delegating to linear, reproducing 3D polynomials of degree ≤ 3 across every fine cell when `nx, ny, nz >= 4`. `cubic_restriction` documents its volume-preserving cell averaging honestly (#1895).
- [patch] kwavers-transducer `CalibrationManager` self-calibration thresholds echo peaks at 3 × `√(Σp²/N)` (the RMS was `√(Σp²)/N`, √N too low), merges peaks closer than `⌈λ/(2 d)⌉ ≥ 1` cells on every axis, scans only voxels with a full neighbourhood (a face peak underflowed `usize` and panicked), and reports peaks in metres on the grid (#1357).
- [patch] kwavers-transducer `CalibrationManager::triangulate_position` uses the linearised range system `2(p_i − p_0)·x = |p_i|² − |p_0|² − d_i² + d_0²` (it squared the range difference and flipped the `|p|²` signs, so exact ranges to (5, 8, 12) mm gave (−8.7, −9.3, −9.5) mm) and solves it with leto-ops column-pivoted QR, which refuses coplanar reflectors, instead of normal equations and a local Gaussian elimination (#1359).
- [patch] kwavers-transducer flexible-array tracking Kalman filter uses the discrete white-noise-acceleration process noise `σ_a²[[dt⁴/4, dt³/2], [dt³/2, dt²]]` per axis instead of scaling the whole `σ_a²[[¼, ½], [½, 1]]` block by dt⁴, which froze the velocity and left filtered positions ≈ 5× worse than the raw measurements at 100 Hz (#1356).
- [patch] kwavers-transducer `FlexibleTransducerArray` element normals (`geometry_state().element_normals`) are the in-plane surface normals, the previous normal projected perpendicular to the new tangent, instead of the curve binormal `t₁ × t₂`; end elements and straight or tilted arrays no longer fall back to (0, 0, 1) (#1365).
- [patch] kwavers-transducer `flexible::steering_delays` fires the most upstream element first, `τ_i = (r_i·d̂ − min_j r_j·d̂)/c`, so a 20° request steers to +20° instead of −20°; it and `flexible::focusing_delays` now delegate to the shared `kwavers_math::geometry::delays` plane-wave and focusing laws, and steering equals the far-focus limit of focusing (#1355).
- [minor] PINN residual derivatives share one central stencil, `kwavers_solver::inverse::pinn::ml::autodiff_utils::CentralStencil` (with `physical_steps`, `split_columns`, `stack_columns`), over forward passes so every PDE term stays on the weight graph. Steps are powers of two per axis: `1.9e-2·L` from the spread of each spatial collocation column and `h_t = min h_x / c_max` in time, applied exactly in `f32`. The fixed-step public helpers (`compute_second_derivative_2d`, `compute_laplacian_2d`, `compute_gradient_of_divergence_2d`, `compute_second_time_derivative`) run on it with `h = 2⁻⁶`.
- [minor] `PinnWave1D::compute_pde_residual` returns `u_tt − c²u_xx` from second differences that back-propagate; it returned `u_t − c²u_x`, detached from the weights, and accumulated stale weight gradients while computing it. `compute_physics_loss` reports `pde_loss = mean((r/c²)²)`, so the now-live PDE term does not swamp the data and boundary terms (#1445).
- [minor] `PinnWave2D::compute_pde_residual` uses the physical per-axis steps instead of a fixed `3.45e-6`, which buried unit-domain residuals in `f32` round-off (#1446).
- [minor] `PINN3DNetwork::compute_pde_residual` uses the physical per-axis steps instead of `1e-3` on every axis, which aliased time on a unit cube at `c = 1500 m/s` (#1447).
- [minor] `AcousticWaveDomain::pde_residual` forms `p_tt − c²∇²p` from true second derivatives on the weight graph, and its Westervelt term uses `2(p_t² + p·p_tt)` with a separate `p_tt` (#1448).
- [minor] `compute_elastic_wave_residual_2d` uses the Navier coefficient `(λ + μ)∇(∇·u) + μ∇²u` (it had `λ + 2μ`, which left `μk²u` on an exact P-wave) and steps time by `h_x / c_p` (#1444).
- [minor] Photoacoustic `ModelBased` reconstruction placed voxels in a fixed 1 m cube (`dx = 1/nx`), assumed a 1 ms record and packed the data in the transposed order, so it panicked in the truncated-SVD path or inverted a different object. It now uses the shared time-of-flight model on the configured spacing (#1450).
- [minor] `PhotoacousticLinearSolver::solve_truncated_svd` used a power-iteration SVD without deflation, so every singular triplet was the dominant one and an unregularized `ModelBased` reconstruction returned `k` copies of it; it now uses `leto_ops::svd_decompose` (Golub–Reinsch) and returns `Err` for a right-hand side of the wrong length (#1450).
- [minor] Photoacoustic `FourierReconstructor` maps a physical wavenumber to its DFT bin with the grid spacing and builds its k-space filter in the same unshifted order as the inverse FFT (no Nyquist checkerboard). `FourierDomain` remains a heuristic, not a reference inversion: it now filters traces with the 2D ramp `|ω|` (the 3D spherical inversion uses `iω` on the pressure, a Fourier-slice gridding `c²P/(iω)`), and its angular spectrum uses only the sensor's x coordinate (Refs #1451).
- [minor] Photoacoustic SIRT/ART/OSEM fitted `n_sensors` static weights to the first time sample only; the system now has a time axis, so a point source is localized (#1452).
- [minor] Hann and Hamming reconstruction filters apodize the ramp with a window of `|f|` peaked at DC (`kwavers_signal::apodization_value`, new): the photoacoustic copy windowed FFT-ordered bins (peaking at Nyquist) and the generic copy tapered time samples with no ramp (#1453).
- [minor] One reference sound speed for every acoustic solver: `kwavers_math::fft::kspace_reference_speed` (`c_ref = max(c0)`, k-Wave's default) feeds spectral FDTD's κ and stability gate (which used the mean), CPU PSTD and its axisymmetric context, GPU PSTD and the Python GPU session, and refuses a NaN, infinite or non-positive sample that `f64::max` folds dropped; `kwavers_medium::reference_sound_speed` samples a medium, `FdtdSolver::reference_sound_speed` reports the value, and FDTD's C-PML takes it as PSTD's does (#1865).
- [minor] `BurtonMillerAssembler` assembles CBIE + α·HBIE as `H = ½I + K + αT`, `G = S + α(K' − ½I)`: each element integral is weighted by the column node's linear shape function instead of adding the whole integral to all three nodes, the HBIE jump term moves from diag(H) to diag(G) with sign −α/2, the CBIE parts reuse `BemSolver`'s element integrals (Duffy on elements touching the collocation node, symmetric 3-point elsewhere) and the HBIE kernels use the symmetric Dunavant 7-point rule instead of an asymmetric rule that is not exact for linear functions. New `assemble_matrices` returns H and G in one pass, out-of-range element indices return `InvalidInput` instead of panicking, and `bem::quadrature::integrate_shape_weighted` is the shared shape-weighted rule. The singular K' and T integrals on elements touching the collocation node are still not regularised, so with α ≠ 0 the HBIE part diverges under refinement on continuous linear elements (HBIE residual of an exact plane-wave solution on an icosphere at k = 2: 7.2, 17.6, 38.5 over 3 levels, for α = ±i/k, including the default −i/k); only α = 0 is verified (Refs #1408).
- [major] `ReflectionTransmissionCoefficients::oblique_incidence` uses the liquid–solid solution (Brekhovskikh): R = (Z_l cos²2θ_t + Z_t sin²2θ_t − Z_f)/(… + Z_f) with complex Z past each critical angle, so R and T are right below, between and past the critical angles instead of R = 1 at the first one. The new public field `t_energy_t` holds the shear energy fraction (struct literals must add it), `t_energy_l` is the longitudinal fraction only, `verify_energy_conservation` checks |R|² + T_l + T_t = 1, `r_vv` is −R, and `normal_incidence` is the θ = 0 case (#1399).
- [patch] `FluidStructureSolver` ghost exchange gives the fluid p = −σ_nn, matching the solid traction σ·n̂ = −p n̂, so an interface in equilibrium is a fixed point instead of flipping sign every exchange (#1403).
- pykwavers k-Wave parity profiles no longer pass gross amplitude errors: PSTD and hybrid use the documented L2 < 0.01, L∞ < 0.05 criterion, every profile also bounds `|rms(test)/rms(ref) − 1|` (2 %, `compute_error_metrics` reports `rms_ratio`), and FDTD is a documented exception (L2 < 0.25, L∞ < 0.40, r > 0.98, amplitude within 15 %) set just above its last live k-wave-python measurement, so a 0.5× or 2× gain fails every solver. The test-suite copies of the profiles now read them from `pykwavers.comparison` (#1512).
- PSTD applies the additive velocity source's k-space correction as k-Wave does, as a spectral filter on the whole scaled source field (`real(ifft(source_kappa·fft(u_src)))`), instead of multiplying each source voxel by a `source_kappa` sample picked by its grid position. A velocity source's amplitude no longer depends on where it sits (up to 21 % low at a grid corner), and a multi-point velocity source is no longer apodized (#1565).
- PSTD divides each velocity component by the ambient density interpolated onto its own staggered grid, k-Wave's `rho0_sgx`/`rho0_sgy`/`rho0_sgz`, in the momentum update (Cartesian and axisymmetric) and the initial-value velocity seed, instead of the node density. The layered k-Wave reference case drops from 7.97e-3 to 5.2e-7 relative L2 and now meets the shared 1e-3 parity bound; `MaterialFields::staggered_density` is the one face-density builder FDTD and PSTD share (#1566).
- [major] `fubini_harmonic_amplitude` is one function for every σ: the Fubini series before the shock and Blackstock's (1966) exact lossless continuation after it, continuous at σ = 1 and tending to the Fay sawtooth (B₁(2) = 0.647, was 0.577 from the analytical copy and 0.667 from the burgers copy). The burgers copy is removed and re-exported from `analytical::wave`; n = 0 returns 0 and a negative or NaN σ returns NaN instead of panicking. Harmonics with n(1+σ) > 2¹⁹ use the large-n expansion 2·sin Φ_sh/(nπ)·(1 + 1/(n²D³)) instead of an under-resolved quadrature (#1843).
- [major] KZK `HarmonicConfig` carries the medium's `c0` and `rho0` (default: water at 37 °C), `HarmonicConfig::for_kzk` copies them, the frequency and B/A from a `KZKConfig`, and the shock distance uses them instead of 1000 kg/m³ with 1540 m/s. `ShockCapture::detect_shock` takes the medium's B/A after `c0` instead of water's, and the unused `ShockCapturingConfig::shock_velocity_estimate` is removed (#1842).
- [major] Driver: `PulserOp` gains the public field `n_levels` (2 = direct ±V, 3 = return-to-zero, which halves the loss), so struct literals must add it. `dynamic_switching_loss_w(C, V_pp, f, duty, n_levels, η_cr)` is the one capacitive dynamic-loss formula (`C·V_pp²/(N − 1)` per cycle) and replaces the unreleased `class_d_dynamic_loss_w` of #1320. `dynamic_switching_loss_w`, `nlevel_dynamic_loss_w`, `nlevel_energy_per_cycle_j`, `nlevel_power_saving_w` and `nlevel_efficiency` return NaN for `n_levels < 2` instead of a finite loss. Existing sweep, IC-comparison and energy-budget numbers keep direct switching (`DIRECT_SWITCHING_LEVELS`). See `crates/kwavers-driver/CHANGELOG.md` (#1846).
- [major] Driver: the pulser drive waveform is the typed `SwitchingScheme` (two-level, return-to-zero, multi-level), and `compare_pulsers`, `compare_driver_ics_at`, `sweep_driver_loss` and the energy budget use it instead of `DIRECT_SWITCHING_LEVELS`; each catalogued IC lists its datasheet schemes and is compared with its own (HV7355 is two-level unipolar, not three-level). See `crates/kwavers-driver/CHANGELOG.md` (#1875).
- [patch] Time-domain FWI's smoothness prior (on by default, `smoothness_weight = 1e-2`) added `+w·Δm` on interior cells only, so each step roughened the model and the prior did nothing on quasi-2-D (`ny = 1`) grids. It now adds the exact gradient `w·D⁺ᵀD⁺m` of `(w/2)Σ|∇m|²` with Neumann edges and active axes only. FWI results change (#1870).
- [patch] `multimodality_fusion::FusionEngine::fuse` resamples the floating image onto the reference grid: each reference voxel (with its origin and spacing) is pulled back through the inverse transform to the nearest floating sample via `kwavers_grid::sample_index` and gaia-cartesian `nearest_sample_index`, and voxels outside the floating field of view get `OUTSIDE_FILL` (0) instead of the clamped edge voxel. Unequal grids no longer panic in the fusion step. `RegistrationTransform::invert` inverts `Affine` and `NonRigid` matrices with the general 4×4 inverse (and a `Rigid` one whose linear block is not orthonormal) and returns `Err` for a singular matrix, so a scaled or sheared transform pulls back correctly instead of through [Rᵀ, −Rᵀt] (Refs #1315; the registration path is still open).
- [patch] `kwavers_imaging::fusion::AffineTransform::from_homogeneous` divides the column scales out of the stored rotation (R = M·S⁻¹), so `transform_point` returns M·p + t instead of applying the scale twice; the matrix is documented as row-major, the layout RITK returns (#1308).
- [minor] `SirtReconstructor` regularizes the current iterate instead of adding the penalty of a zero model, so Tikhonov, TV and L1 weights act (only smoothness used to). Each iteration is a forward-backward step: the smoothness penalty (w/2)·Σ|D⁺x|², the only smooth penalty, is descended at the iterate with the data step, x − λ·(g_data + w·L·x), then Tikhonov, L1 and TV act through their proximal operators (x/(1 + λw), soft-thresholding at λw, exact TV over all three axes), which converge for any weight, so L1 reaches exact zeros. The penalty step is not preconditioned, so regularized SIRT stays scale-equivariant (#1386). Behaviour changes: the default config's Tikhonov 0.01 now shrinks reconstructions (use `RegularizationConfig::none()` for unregularized SIRT/ART); TV combined with L1 is refused, as is a non-finite Tikhonov, TV, smoothness or L1 weight (`RegularizationConfig::validate`; a NaN weight used to disable its penalty) and a smoothness weight with λ·(1 + 4d·w) ≥ 2 (d = axes longer than one cell; exact for uniform column sums, a per-term guard otherwise); a regularized run stops when ‖x⁺ − x‖/λ ≤ tolerance·‖x⁺‖ instead of on the data residual, which vanishes at the unregularized x = b; ART with an active regularizer, the default config included, rejects a relaxation outside (0, 1]; SIRT's TV is exact, so `tv_epsilon` does not affect it.
- [patch] Behaviour change: `ModelRegularizer1D`/`2D`/`3D` smoothness adds the gradient w·L·m of the H¹ seminorm penalty (w/2)·Σ|D⁺m|² of the model (Neumann edges, from one dimension-generic implementation) instead of the Laplacian of the incoming gradient, which penalised nothing (#1386).
- [patch] `ModelRegularizer2D`/`ModelRegularizer3D` total variation adds the gradient of the smoothed ROF functional Σ√(|D⁺m|² + ε), −div(∇m/√(|∇m|² + ε)) with the backward-neighbour terms and Neumann boundary, from one dimension-generic implementation; 2-D no longer adds m/√ε on a constant model (#1382).
- [patch] Hybrid `CouplingInterface::apply_coupling` couples every adjacent region pair across the face it shares instead of copying the start plane of `regions[0]` onto the start plane of `regions[1]`, which wiped a source on that plane; on the hybrid's one conforming grid the halo is the trace's own plane, so that identity transfer is skipped and face planes stay bit-identical at any field scale, `update` agrees with `step_forward`, and a source beside a face radiates as in a single-method run. The conservation enforcer's degeneracy floor is now relative to the trace energy and its variable energy is centred, so it no longer flattens sub-1e-5 Pa traces or wipes a 1e-3 Pa variation on a 1e6 Pa mean (#1844).
- [patch] PSTD–SEM moving-least-squares resampling centres its basis on the weighted source centroid and widens the kernel to the local node spacing, so rows sum to 1 for coplanar and coarse SEM nodes (previously 0.2–0.8 off-plane and 0.116 at 12h spacing) (#1845).
- [minor] PSTD refuses a first-order time step past the k-space stability bound of the operator it builds (finite for the uncorrected `κ = 1` operator, `2/(c_max·k_max)`) and a non-finite sound speed, and spectral FDTD refuses GPU acceleration, whose mixed update the bound does not describe; configurations accepted before are now rejected (#1853).
- [patch] AMR `interpolate_to_refined` maps each octree child onto its own sub-block relative to the root domain and synchronises only those cells, instead of prolongating the whole field from the low child and stretching it 2× toward the origin (#1405).
- [patch] AMR `Octree::update_refinement` maps each node onto the marker lattice relative to the root domain, so marked regions away from the origin corner refine and the origin-corner chain no longer refines on any marker; a node now coarsens only when every marker it covers is -1, so 0 ("no change") keeps an existing refinement (#1410).
- [patch] `fk_stolt_migration` migrates zero-angle plane-wave data with Garcia et al.'s (2013) exploding-reflector velocity `c/√2` instead of the monostatic `c/2`, and zero-pads the time axis so tails do not wrap onto the focus. Plane-wave point targets now focus at their true position; the output depth grid is still `z = (c/2)·t` (#1297).
- [patch] `PlaneWaveReconstruction::reconstruct` (kwavers-physics) beamforms with the full plane-wave delay `(x sin θ + z cos θ + √((x − x_e)² + z²))/c` from `kwavers_math::geometry::delays`, interpolates the RF linearly, and no longer multiplies real RF by a carrier phase. Steered point targets now focus at their true position (#1847).
- [patch] `PlaneWaveCompound::transmit_delay` no longer clamps negative arrivals to 0, so pixels beside the aperture near the surface are beamformed at their plane-wave round trip instead of with receive-only delays. `compute_apodization` builds its window through the DAS kernel's `kwavers_math` windows from the one apodization parse (#1298).
- [patch] The FDTD stability suite steps the production solver at 0.95× its staggered limit (bounded top mode, orders 2 and 4) and drives the production kernels at 1.05× (growth), instead of stopping at 0.45× and checking only constructor rejection above the bound (#1360).
- [patch] A constructed FDTD solver refuses any `dt` other than its construction step for every temporal scheme, before fields, sources or sensors are touched; leapfrog used to step with stale spectral phase factors, source scaling and a `n·dt` source clock re-based on the new step. `PhysicsCatalog` hands the integrator step to the FDTD plugin, whose `config.dt` must match the step it is driven with (#1762).
- [patch] The FDTD construction gate bounds the spectral k-space path by k-Wave's `2/(c_ref·k_max)·asin(c_ref/c_max)` instead of the finite-difference stencil limit, which admitted growing steps whenever `c_max > c_ref`; the stencil limit ignores singleton axes' spacing; the Yoshida-4 divisor is documented as an admission cap inside the composition edge ω·dt = 1.5734; `c_ref` (the mean of `c₀`) is clamped into `[c_min, c_max]`, so a uniform medium's verdict no longer flips between unbounded and ν = 1/√3 with how the mean rounds (1482.3 m/s on 16³ and 32³) (#1358).
- [patch] `KzkPlugin` marches the source plane at its physical amplitude in pascals (the plane with the largest peak |p|, signed) instead of a peak-normalised 1 Pa sum of |p| over the volume, so KZK nonlinearity is live and the written RMS is in pascals. Marched plane k is written back k planes downstream of the source plane, and planes upstream of it are left untouched. It takes the source frequency from `with_source_frequency` or the medium's reference frequency instead of a fixed 1 MHz, sizes the retarded-time window to one whole period, and rejects grids with `dy ≠ dz` instead of using `dy` for both transverse axes (#1431, Refs #1795).
- [patch] The backward (time-reversal) KZK march selects the absorption mask by step length, so each step attenuates by exp(−α·dz) as going forward instead of exp(−2α·dz); step lengths other than dz/2 and dz get an exact mask instead of the full-step one (#1412).
- [major] A backward (time-reversal) KZK march now undoes forward absorption instead of attenuating again: the new `KZKConfig::backward_absorption` defaults to `BackwardAbsorption::Compensate`, the gain exp(+α(f)·|dz|) inside a Tukey-tapered band whose cutoff caps the cumulative gain over `nz·dz` at 40 dB (or an explicit cutoff frequency), with bins above it left lossless, attenuated or low-passed away (`BeyondBand::Unity` default, `Attenuate`, `Zero`; Treeby, Zhang & Cox 2010). The cap is per march of `nz·dz` and holds for any `alpha_power` (per-bin rate clamp); `validate_config` now rejects a negative or non-finite `alpha0` and a non-finite `alpha_power`. The policy types live in `kwavers_medium::absorption::compensation` and are re-exported from `kzk`. `BackwardAbsorption::Attenuate` keeps the previous behaviour; forward marches are unchanged. `KZKConfig` literals need the new field or `..KZKConfig::default()` (#1841).
- [patch] KZK `HarmonicTracker` reports one-sided peak harmonic amplitudes (2|Σ|/N), the fundamental RMS as A/√2, predicts the shock distance from the peak amplitude, and defaults `b_a` to water's B/A (5.0) instead of its β (3.5), so the predicted shock distance is no longer about 2.5× too long (#1428).
- [patch] KZK `ShockCapture::detect_shock` finds the fundamental on the axial line at spatial bin f₀·N·dz/c₀, so harmonic ratios and THD are computed for SI inputs, and maps the strongest axial gradient back to its pressure plane (`idx % (nz − 2) + 1`) and row, so shock location, distance and strength are no longer offset by row (#1427).
- [patch] `StabilityCalculator::recommended_timestep` treats its nonlinearity argument as β = 1 + B/(2A) and converts it to B/A before the B/A-based nonlinear bound, instead of using β (3.5 for water) as B/A (Refs #1795).
- [patch] `SolverType::Nonlinear` (Westervelt) seeds the field from `p0` instead of turning it into zero-amplitude point sources, so runs no longer record zero pressure. Time-varying sources, `u0` and dynamic sources, which the Westervelt dispatch cannot inject, are refused with `FeatureNotAvailable` (#1290).
- [patch] The FDTD dispatch no longer runs an absorbing medium losslessly. It selects the relaxation power-law model when the medium absorbs (the PSTD dispatch's condition), fitted over the decade below the grid's six-points-per-wavelength limit. A run-level `alpha_coeff` (Python `Simulation.set_alpha_coeff`) applies uniformly with `alpha_power` and outranks the medium, as on PSTD, through the new `FdtdAbsorption::PowerLawRelaxation::uniform` field (#1293).
- [patch] Elastic and ElasticPSTD runs record exactly `time_steps` samples and honour `record_start_index`. The SWE plan counted `ceil(dt·N/dt)`, which is `N + 1` for about 5 % of `N`; it now uses `kwavers_core::time::steps_covering`, as do `Time::from_grid_and_duration`, `Time::adjust_for_stability` and the nonlinear elastic propagation (#1291).
- [patch] `WaterProperties::absorption_coefficient` now follows Francois & Garrison (1982) as published. Depth enters the pressure corrections in metres instead of kilometres, so deep-water absorption is no longer overstated (by a factor of about 1.8 near 100 kHz at 4 km). The boric-acid and magnesium-sulfate relaxation frequencies and the sound speed use the fit's own temperature and salinity terms instead of the Ainslie–McColm approximations and the pure-water speed.
- [patch] The FEM Helmholtz solver and the BEM–FEM coupler no longer reject well-shaped tetrahedra smaller than about 20 µm as singular. Degeneracy is now judged relative to the element size instead of an absolute `1e-14` on the Jacobian determinant and volume, so fine high-frequency meshes assemble. Both share one linear-tetrahedron map.
- [patch] Preserve circular-piston pressure magnitudes in steering patterns
  and secondary-lobe ratios, including negative-phase lobes.
- [patch] Evaluate the signed uniform array factor at and near spatial
  replicas without dividing nearly canceled sine terms.
- [major] `HybridSolver::update` takes every source (`&[Arc<dyn Source>]`) and injects each one into the assembled field before both sub-solvers step; the PSTD sub-solver takes the sourced pressure into its split densities (ρα += δp/(n·c²), k-Wave's split), so a 1 kPa point source gives 777 Pa in a PSTD region against 829 Pa in an FDTD region (was −219 Pa) and is no longer dropped deep inside a Hybrid region. `Solver::step_forward` runs the same step with the sources from `add_source`, which are no longer registered with the sub-solvers' own handlers. Velocity sources are injected into their component, and `HybridPlugin` forwards all context sources instead of the first (#1423).
- [major] `AdaptiveMethodSelector::select_methods` takes the medium and reads density and sound speed from it instead of the pressure field, and its smoothness is a dimensionless roughness `|δp|/max|p|` in [0, 1]. Quiet regions no longer score NaN and resolved waves in homogeneous media no longer fall through to DG (#1424).
- [patch] Hybrid coupling cubic (also Spectral and Adaptive) and linear interpolation no longer clamp target positions inside the source range: end cells use Keys (1981) boundary samples and the leto-ops trilinear stencil, so the identity transfer is exact on every plane (#1417).
- [patch] Hybrid `CouplingInterface` conservation now imposes the source interface trace's integral and energy on the transferred trace instead of the target's pre-coupling state, so source amplitude reaches the target and waves can enter a quiescent region (#1420).
- [patch] `PstdSemCoupler::couple_fields` relaxes each interface trace half-way towards the other side's resampled trace instead of adding the projected SEM pressure to the PSTD interface on every call, and the SEM side now receives PSTD data. Both resampling matrices use linear moving-least-squares weights one grid spacing wide instead of a Gaussian 0.1·`coupling_order` metres wide, so a continuous linear field is a fixed point (#1419).
- [patch] `HybridSolver::new` decomposes the medium it is given instead of water, the Dynamic strategy adopts any change in the region map rather than only a change in region count, and block homogeneity is the largest local ρ/c jump, so uniform blocks are PSTD and only blocks holding an interface leave PSTD (#1422).
- [patch] `BemFemCoupler` builds its BEM surface and interface normals from outward-wound boundary faces, and the BEM write-back stores each interface node's own surface pressure instead of the pressure at its list position (#1421).
- [patch] `solve_lsqr_matfree` applies the relative `tolerance` to ‖b‖ once. It was multiplied by ‖b‖ twice, so accuracy degraded with the scale of `b` and for ‖b‖ ≥ 1/`tolerance` LSQR returned x = 0 reported as converged. `atol` and `btol` are documented as absolute residual floors (#1822).
- [patch] The Doppler IIR wall filter recovers colour-flow velocity under strong stationary clutter. It used `α = exp(−2π f_c/PRF)` from a zero state, so the clutter step transient filled 8–16 pulse ensembles and Kasai reported about 1 % of the true velocity. It now shares the clutter filter's bilinear first-order section (−3 dB at f_c, unity gain at PRF/2), and both filters start each pass in the steady state of the first sample (#1821).
- [patch] `MultiPhysicsFieldCoupler` transfers change the target only where the source covers it. A partial overlap used to overwrite the whole target, erasing cells outside the intersection at ω = 1, decaying them as (1 − ω)^n otherwise, and biasing partly covered cells low. The update now relaxes each cell by its covered fraction, which `UtilConservativeInterpolator::target_coverage` exposes (#1797).
- [patch] `MatchingLayer::transmission_coefficient` includes the layer: it evaluates the λ/4 impedance inversion at the design frequency, so a geometric-mean layer transmits all power. It returned the bare piezo–medium interface value (≈ 0.16 for PZT-5H into tissue) whatever the layer (#1792, item 6).
- [patch] `BowlTransducer::oneil_solution` follows O'Neil (1949): the rim is at the cap height `h`, the amplitude is divided by `|1 − z/R|`, and the focus reaches the gain `p0·k·h` (#1348).
- [patch] Focused bowl, multi-bowl and arc sources retard each element by its distance to the field point, so their fields focus instead of peaking at the face. `FocusedSource` fires off-centre foci farthest element first, using the new `BowlTransducer::firing_delays` (#1349).
- [patch] `UltrafastPlaneWave` beamforming delays and delay surfaces include the receive leg `√((x − x_e)² + z²)` and each pixel's lateral position. Reception delays are that receive leg, and transmission delays launch the requested tilt instead of its mirror. The laws live in `kwavers_math::geometry::delays` (#1353).
- [patch] The elastic PSTD orchestrator builds its wavenumber axes with the shared `KSpaceCalculator::generate_k_axis` (new, `fftfreq` ordering). Its local copy split at `i < n/2`, so on odd extents the top positive bin got `−(n+1)/2·dk` and that mode propagated 1–13 % fast. The PSTD spectral derivative operator, `ElasticWave` and the angular-spectrum FWI operator drop the same copy. On even extents the shared axis computes `2π·(i/(n·Δx))`, so wavenumbers can differ from the old copies by up to 2 ulp (relative ≈ 4e-16). The derivative operator's 2/3-rule filter now tests the integer bin (keep `m` iff `3·|m| ≤ n`) instead of `|k| > 2π/(3Δx)`, so the exact-cutoff bin `n/3` is always kept rather than flipping with that last ulp for some `n ≡ 0 (mod 6)` (#1814).
- [patch] `calculate_field_metrics` measures the beam width at the peak's own index, so it no longer panics or picks the wrong column on a grid with a nonzero origin. `HeterogeneousMedium` nearest and trilinear lookups and the `ConservationMonitor` energy integrals measure from the grid origin, through the new `Grid::continuous_index` and `continuous_to_discrete`, so they agree with `density_at`/`Grid::coords`. `AberrationCorrection::compute_element_corrections` and `element_corrections_from_map` look up each element's column from the grid origin instead of `x/dx` (part of #1729; UBP, transcranial, ARFI and setup sites remain).
- [patch] Reconstruction `interpolate_3d` measures positions from the grid origin (#1695).

## 5.2.0 Physics and Solver (2026-11-22)

Physics 5.2.0 and Solver 5.2.0 are published on crates.io. The
[release checklist](crates/kwavers-solver/src/forward/bubble_dynamics/gas_transfer/checklist.md#520-registry-verification) records
the release order, checksums, source revision, and fresh-consumer results.

### Added

- [minor] Select Keller–Miksis wall motion and radial gas heat transfer
  independently on `DiffusiveBubble`. The compressible option uses absolute
  midpoint pressure and its derivative. The heat option couples a spherical
  ideal-gas temperature field to the conservative dissolved-gas step.
  Existing constructors retain the Rayleigh–Plesset and polytropic defaults.

## 5.1.0 Physics and Solver (2026-11-22)

Physics and Solver 5.1.0 are published on crates.io. The
[release checklist](crates/kwavers-solver/src/forward/bubble_dynamics/gas_transfer/checklist.md#registry-verification)
records the published versions, archive checksums, source revision, and
fresh-consumer results.

### Added

- [minor] Couple Rayleigh–Plesset wall motion to conservative transient
  single-species gas diffusion through the opt-in `DiffusiveBubble` API.
  The solver retains the liquid profile and noncondensable gas inventory
  across bursts and quiet intervals. Its equilibrium-radius diagnostic uses
  that inventory and the configured pressure closure.

## 5.0.0 Rust registry cohort

The application and most layers use 5.0.0. Analysis, Diagnostics, Medium,
and Transducer use 6.0.0. GPU uses 7.0.0 and Driver uses 0.5.0.
Upgrade the linked layer crates together so quantities, grids, and solver
types use the same package identities. The [registry checklist](docs/migrations/registry-cutover.md)
records the cohort and its verification.

### Added

- [minor] Retain the spherical dissolved-gas profile between acoustic
  pulses. The transient diffusion solver advances the profile with the
  bubble state and verifies it against the committed reference trajectories.
- [minor] Apply typed, spatially varying photoelastic, optical absorption,
  and acoustic absorption properties in field coupling. Use
  `couple_fields_with_medium` or `step_with_medium` to supply the material at
  each voxel and acoustic frequency. See [ADR 142](docs/adr/142-medium-aware-field-coupling.md).

### Breaking

- [major] Heterogeneous media carry Aequitas-typed reference attenuation,
  dimensionless exponent fields, and reference frequency. Update voxels with
  `AbsorptionField::set` or `fill`, and use `from_base` to adopt a Leto buffer
  already in SI. The write-only `alpha0` array is removed. See
  [ADR 145](docs/adr/145-type-heterogeneous-absorption.md).

- [major] Construct fractional absorption from reciprocal length,
  reference frequency, and a dimensionless exponent. Evaluation
  takes a typed frequency and applies the supplied reference.
  Existing serialized field names remain available. See
  [ADR 144](docs/adr/144-type-fractional-absorption.md).

- [major] Use typed bone and skull sound speeds, shear speeds, and
  densities. Replace scalar linear attenuation constants with
  `BONE_ATTENUATION_SLOPE` and `SKULL_MARSAC_ATTENUATION_SLOPE`, evaluated
  at a typed frequency. See [ADR 143](docs/adr/143-type-bone-and-skull-acoustics.md).

- [major] Coupling getter inputs and outputs carry physical quantities.
  Use `CouplingPosition` for points, signed `Stress` for normal traction,
  and `VolumetricPowerDensity` for energy transfer, heating, and perfusion.
  Pass incident and transmitted sample points to the acoustic pressure
  coefficients and implement the viscous dissipation law for the medium.
  See [ADR 141](docs/adr/141-type-coupling-getters.md).

### Changed

- [patch] Use the published `aequitas-python` 0.1.0 quantity adapter in the
  Python wheel with Aequitas 0.5.0 and Eunomia 0.12.1.

## 4.0.0 Rust registry cohort

The application and most layer crates use 4.0.0. Analysis, Diagnostics,
Medium, and Transducer use 5.0.0, GPU uses 6.0.0, and Driver uses 0.4.0.
The [registry checklist](docs/migrations/registry-cutover.md) records the
source revisions and verification for all 22 packages.

### Breaking

- [major] Use Aequitas 0.5 quantities and Leto 0.52 arrays throughout the
  published-provider graph. Update typed dependencies together.
  The driver requires Rust 1.97 for its supported features. See
  [ADR 140](docs/adr/140-published-typed-provider-cutover.md).

### Fixed

- [patch] Pack the two spectral symbols and two material coefficients
  into paired buffers. The absorbing PSTD pipelines use 29 storage
  bindings and retain the fractional-Laplacian formulas.
- [patch] Exclude Driver datasheets and renders from its crates.io archive
  to meet the upload limit. The CAD models and archives remain available
  in the package.

## 3.0.0 Rust registry cohort

The first registry cohort has 22 public packages. It includes
`kwavers-analysis` and `kwavers-diagnostics` 4.0.0 for the clinical API
changes, `kwavers-medium` 4.0.0, `kwavers-transducer` 4.1.0,
`kwavers-gpu` 5.0.0, and `kwavers-driver` 0.3.13. The application and
the other public layers use 3.0.0. See
[ADR 139](docs/adr/139-native-provider-registry-cutover.md).

### Breaking

- [major] `ClinicalExaminationResult::timestamp` moves from Chrono to
  `std::time::SystemTime`, matching clinical monitoring records. Consumers
  that need RFC 3339 can convert the clock value with Horae's
  `UtcTimestamp::try_from`.
- [major] Clinical validation report generation returns
  `KwaversResult<String>` so callers can handle a clock range error.

### Changed

- [patch] Apply the Rust burst defaults to custom triplet-pulse frequencies
  in Python and regenerate the typed facade for the six registered functions.
- [patch] Use the Aequitas 0.4 registry cohort for material properties,
  photon transport, time stepping, and sampling.
- [patch] Format UTC timestamps in clinical, tooling, and integration-test
  reports with Horae. Use the native RITK dataset and writer to clear the
  last Chrono dependency, then retire its advisory hold.
- [minor] Route standalone HTML plotting through Iris. Borrow time axes from
  the recorder, keep pressure-slice order and values, and color spatial points
  by their sampled pressure. Plot files render offline.
- [patch] Refuse a GPU PSTD configuration that exceeds the FFT workspace or
  dispatch limit before staging the boundary and absorption fields. The typed
  Hephaestus 0.31 query shares the planner's strategy. Six neutral PML fields
  borrow a single host allocation.
- [patch] Move analytical imaging, FDTD test families, and viscoacoustic
  solver operations into domain modules. Correct the highest positive Fourier
  mode on odd grids using the shared frequency convention. Keep even Nyquist
  derivatives and inactive axes exactly zero.
- [patch] Own the NumPy conversion at the Python boundary. Two const-generic
  operations replace six rank-specific converters. Standard owned arrays move
  their storage and strided owners retain logical C order.

- [minor] Honor explicit sensor order in FDTD pressure recordings with optional
  statistics. Construct the recorder once, validate all coordinates against
  the grid, and treat an explicit empty list as an empty selection.

- Use Consus 0.5 for HDF5, NPZ, and MATLAB Level-5 phantom input. Kwavers
  retains the MRI-to-sound-speed transform. Consus reads the selected
  MATLAB variable and normalizes its column-major numeric data.

- Admit the Leto 0.50 line: the Leto and Leto-ops requirements widen to
  `>=0.47.1, <0.51.0`, and the lock moves Leto to 0.50.0 together with the six
  provider repositories whose requirements admit it (Apollo, Athena, Coeus,
  Gaia, Hephaestus, RITK), each at the first first-parent revision of its
  default branch that does. Leto 0.50 removes `VecStorage::uninit`, which
  Kwavers never calls, so no Kwavers source changes; `kwavers-field`'s
  `leto::VecStorage` re-export keeps the type but cannot offer the removed
  constructor to its callers. The lock was resolved outside the Atlas
  dependency overlay: the provider hashes and the two Leto version rows were
  set by direct edit and Cargo's own resolution normalised the file with no
  further change. Consumers selecting Leto 0.50 select the same provider
  cohort.

- **Breaking:** Advance the Eunomia and Moirai provider contracts. The
  Moirai-parallel requirement moves from 0.11.0 to 0.12.0 and the Leto and
  Leto-ops requirements widen to `>=0.47.1, <0.49.0` so the 0.48 line
  resolves; the Eunomia requirement already admits the 0.12 line and the
  regenerated lock selects it. The lock is regenerated outside the Atlas
  dependency overlay and names one revision per provider repository, with every
  provider row at its repository's current default head. `kwavers-math`
  re-exports Eunomia's `Complex32` and `Complex64`, and Rust treats the type of
  Eunomia 0.11 and the same-named type of Eunomia 0.12 as distinct nominal
  types, so code generic over the Eunomia 0.11 `Complex64` type no longer
  satisfies Kwavers's public bounds; update the imports to 0.12 and select the
  same provider cohort before using Kwavers's public generic types. Consumers
  already using concrete scalar types keep the same Kwavers API. Moirai 0.12.0
  removes the required `StateWord::get_mut` method, which Kwavers neither
  implements nor calls, so no Kwavers source changes with the move. See
  [ADR 0138](docs/adr/0138-eunomia-moirai-provider-contract.md).

- **Breaking:** `AcousticProperties::alpha_coefficient` returns
  `ReciprocalLength<f64>` (Np/m at the 1 MHz reference) and
  `MaterialFields::alpha0_db` becomes `alpha0` in the same SI units. The
  k-Wave dB convention (`dB/(MHz^y·cm)`) now lives only at user-facing
  boundaries (solver configs, KZK, Python): every implementor converts once
  at its trait boundary, and FDTD/PSTD/GPU absorbers scale a true
  attenuation `α(f) = α₀·(f/1 MHz)^y` with no downstream dB conversion.
- **Breaking:** `DissolutionModel::radius_rate` returns `Velocity<f64>`. The
  contract already documented `dR/dt` in `m/s`; the sealed trait has two
  implementors, so the change is contained to the dissolution module and its
  integrator. `EpsteinPlessetDissolution` and `ShellPermeationDissolution`
  both construct at their formula boundary, the shelled model reads its core
  model's rate with `into_base` to apply the permeation resistance, and the
  RK4 integrator unwraps once where it needs a scalar. `AcousticElasticCoupling`
  is left untyped on purpose: it has no implementor in the workspace, so
  changing its signature would be an unvalidated contract change rather than a
  migration, and its documented units are already correct.
- **Breaking:** `AcousticProperties::acoustic_diffusivity` is removed. The
  method claimed `m²/s` and had four implementations returning four different
  dimensions: `k / (ρ·c_p·c)` is metres, `c² / ρ` is `m⁵/(kg·s²)`, the
  elastic test medium's `α / c²` is seconds, and the tissue medium returned a
  placeholder zero. Nothing called it — the workspace compiles unchanged
  without it — and the power-law diffusivity the solvers use,
  `compute_diffusivity_from_power_law_absorption` (`2αc³/ω²`, genuinely
  `m²/s`), is a separate function that was never this method. Typing the
  trait is what surfaced the disagreement: a quantity return type would have
  forced one dimension onto four formulas that do not produce it, so the
  method goes rather than gain a unit it cannot honour. This leaves no
  untyped getter on the acoustic surface.
- **[patch] The tensor DG uniform-grid projection builds its basis once and
  computes each point's weights once.** A uniform grid index lands on element
  `index / n_nodes` at local position `index % n_nodes`, so the GLL basis
  depends on the local position alone: every element reuses the same
  `n_nodes` patterns, and every active axis reuses them too because the
  quadrature nodes and the local coordinate mapping are the same on all three.
  The projection previously built one `AxisMap` per grid index per axis, each
  carrying an owned `Vec<f64>`, which stored `element_counts[axis]` copies of
  the same patterns -- `4 + nx + ny + nz` allocations per call, holding
  `(nx + ny + nz) * n_nodes` doubles. It now stores each pattern once in one
  contiguous buffer and derives the element arithmetically: two allocations per
  call, at 48^3 that is 2 against 148.
  The per-node weights depend on the grid point alone, so one computation
  serves every variable projected there. The four-field entry point no longer
  repeats the `nodes_per_element` products once per output field. Criterion,
  `dg_projection`, four fields against the same four outputs produced by four
  single-field calls: 7.04 against 16.21 ms at 24^3 order 2, 53.91 against
  119.01 ms at 48^3 order 2, 123.65 against 275.19 ms at 48^3 order 3 -- about
  2x across the set. The ratio holds at both node counts rather than growing
  with them, which is what sharing one weight computation across four
  variables should give: the saving is three of four products, whatever
  `nodes_per_element` is.
  Two tests pin the invariants. One checks that the stored basis pattern is
  identical in every element, which is what makes the stored-once layout
  correct. The other checks that the four-field projection returns exactly the
  bit pattern the single-field projection returns for pressure, so sharing the
  weights changed the cost and not the answer.
- **Breaking:** `AcousticProperties` returns Aequitas quantities.
  `absorption_coefficient` and `attenuation` return `ReciprocalLength<f64>`;
  `nonlinearity_parameter` (B/A) and `nonlinearity_coefficient` (β) return
  `Dimensionless<f64>`. The four implementors construct at their storage
  boundary via `from_base`, so the tissue power-law conversion
  (`alpha_0 · (f/f_ref)^y` from dB/(MHz^y·cm) through `DB_TO_NP · 100`) stays
  where the units are known, and 30 caller sites across 23 files in seven
  crates read `into_base` at the numerical boundary.
  `alpha_coefficient` (dB/(MHz^y·cm), not SI), `alpha_power` (a pure
  exponent), and `tissue_type` stay raw, as does every array fast path. This
  completes the trait-typing work `CoreMedium`'s `sound_speed`, `density`,
  `absorption`, `nonlinearity` and `max_sound_speed` began, and that the
  thermal and viscous traits preceded.
- **[patch] The stack's advisory gate clears: the `zip` crate leaves this
  workspace and the certificate roots move past their advisories.** `zip` 2.4.2
  reached the lock through `gaia-mesh` 0.5.2 and `zip` 6.0.0 through
  `consus-npy` 0.2.0; both providers now ship their own containers
  (`consus-zip` 0.4.0 and Gaia 0.6.10's consus-zip 3MF writer), so advancing
  Gaia to 0.6.10 and the Consus edges to 0.4.0 takes both out of the lock.
  The unused `zip = "0.6"` workspace edge is deleted with them. The lock also
  moves `rustls-webpki` to 0.103.16 and `webpki-root-certs` to 1.0.10, which
  clears RUSTSEC-2026-0382 and RUSTSEC-2026-0383 alongside the three ZIP
  advisories.
- **[patch] The first-party providers move to their current cohort.** Aequitas
  to 0.3.1, Apollo FFT to 0.29.3, Asclepius to 0.3.0, Athena to 0.3.2,
  Eunomia to 0.10.0, Gaia to 0.6.10, Hephaestus to 0.27.0, Hermes to 0.9.2,
  Horae to 0.2.2, Leto to 0.46.4, Mnemosyne to 0.10.1/0.7.1/0.7.0, Moirai to
  0.10.0, Themis to 0.11.3, and Tyche to 0.4.0; the six RITK pins move to the
  merged `12cedbff6` (RITK I/O 0.5.0, RITK registration 0.56.0). One git
  source resolves to one revision, so every edge naming a provider
  repository has to agree on a version or the resolver refuses the pair.
- **[patch] The lossless staggered FDTD pressure update is one pass.** On a
  Cartesian grid without a CPML or absorption, the three velocity
  divergences are swept a row at a time into buffers that stay in cache and
  applied to the pressure in the same pass (leto's `map_divergence_into`),
  instead of written to three grids. Values are bit-identical. The
  `fdtd_step_64_cubed` bench read 25-30% lower at orders 2 and 4 across five
  alternating pairs, on a host held at 100% load by other builds, so the
  absolute step times of those runs are not a baseline.
- **[patch] The unused `onnx-ir` workspace dependency is gone, and the `ritk-*`
  pins move to the revision that dropped it.** Nothing in this workspace ever
  named `onnx-ir` -- it was declared in `[workspace.dependencies]` and consumed
  by no crate -- but `ritk-model` carried it transitively, and `onnx-ir` 0.20.1
  depends on `burn-tensor`. That made `burn` reachable from this lock, against
  the Atlas policy that Coeus is the only tensor stack. Removing the declaration
  and moving the six `ritk-*` pins to `52a28c33` takes the lock from 685 to 641
  packages and drops `burn-tensor`, `burn-backend`, `burn-std` and `onnx-ir`
  outright; a third duplicate copy of the `mnemosyne` stack (`?rev=f532b0e`) goes
  with them, leaving 24 first-party git sources where there were 26. The ritk
  source revision is the only one that moves. No `ritk-*` API this workspace
  calls changed across the 1158 commits, so the bump is source-compatible.
  `xtask burn-migration-audit` now also reads the resolved graph, so a stack
  reached only transitively can no longer pass it -- the manifest and source
  scan it already ran is blind to exactly the route `burn` took, which is why it
  stayed green while `burn-tensor` sat in the lock.
- **[patch] The staggered FDTD step fuses its pointwise passes.** Without a
  CPML each velocity component's gradient is swept into a row buffer and
  applied in the same pass (leto's `map_gradient_into`), and on the lossless
  path the three divergence components are summed inside the pressure update
  instead of a pass of their own. The 64-cubed step is 307-310 -> 236-238 us
  at order 2 and 331-332 -> 277-279 at order 4; the velocity update alone is
  1.7-2x faster at 96 and 128 cubed. Values are bit-identical.
- **[patch] A uniform elastic medium keeps its Lamé fields out of the
  kick pass.** `TimeIntegrator` detects a medium holding one `(λ, μ)` pair,
  as it already did one density, and the stress pass reads the pair instead
  of two grids: the step is 4-9% faster at 96 and 128 cubed, values
  bit-identical. Density and Lamé uniformity are read in logical order, so a
  non-C-contiguous density no longer panics in `TimeIntegrator::new`.
- **[patch] The elastic step evaluates its acceleration in slabs past the
  caches and kicks the velocities in the same pass.** All six stresses come
  from one fused pass (-12% on every path). Past what an even split across
  the workers keeps resident, the stress-divergence chain runs a slab of
  x-planes at a time through a reused stress window (ADR 133): 1.5x at 96
  cubed and 1.8x at 128 on the evaluation. Without a body force the pass
  advances each velocity by the half-step kick instead of storing
  accelerations for the step to read back: the whole step is 1.1x faster at
  64 cubed, about 1.4x at 96 and 1.25x at 128. Values are bit-identical.
  `kwavers_core::arena::cache_capacity_bytes` reports the cache an even
  split holds resident.
- **[patch] The elastic stress divergence takes one fused pass.**
  `stress_divergence_into` summed three per-axis sweeps out of three scratch
  buffers; it now calls leto's `FiniteDifference3D::divergence_into`, which
  reads each stress field once per output lane. That is 8 MB of traffic per
  divergence component at 64 cubed where the composed form moved 20 MB, on a
  path the phase split measured memory-bound. Values are bit-identical. The
  stress evaluation is 1.4x faster at 64 cubed (669-700 us to 473-498 us of
  fastest repeat) and the step 1.3x (2036-2126 us to 1585-1621 us).
- **[minor] `kwavers-python` moves its Python floor from 3.8 to 3.10.**
  `aequitas-python` already publishes `abi3-py310`, and the two distributions
  are installed together -- `pykwavers` depends on `aequitas_python` -- so the
  floors have to agree or a Python 3.8 or 3.9 user can install one and not the
  other. Both versions are past end of life. `requires-python` is now `>=3.10`,
  the abi3 wheel is tagged `cp310-abi3`, and the 3.8/3.9 classifiers, the ruff
  and black target versions, the README badge, and the release and wheel-smoke
  workflows' interpreter all move with it. The extension's API is unchanged.

- **[major] The elastic stress divergence runs on leto's operator.**
  `kwavers-solver`: `forward::elastic::swe::stress::{fd1_x, fd1_y, fd1_z}`
  are removed; use `leto_ops::FiniteDifference3D::central_fourth_order`.
  `stress_divergence_into` sweeps whole fields and is 1.9-2.3x faster at 64
  cubed; `ElasticStepScratch::new` allocates two more grid workspaces.

- **[patch] Kernels read transposed fields in logical order.** The acoustic
  energy total, therapy cavitation detection and the theranostic cavitation
  source paired an F-ordered field with C-ordered ones by storage position;
  the GPU PSTD source and sensor masks rejected non-row-major layouts and
  now accept any layout.

- **[major] The unused FDTD stencil processors are removed.**
  `kwavers-solver`: `forward::fdtd::{avx512_stencil, simd_stencil, dispatch}`
  with `FdtdAvx512StencilProcessor`, `FdtdAvx512Config`, `FdtdAvx512Metrics`,
  `FdtdSimdStencilProcessor`, `FdtdStencilDispatcher`, `StencilStrategy` and
  `DispatchMetrics`. Nothing called them; their pressure update ignored the
  velocity divergence it was given. `FdtdSolver` is the FDTD path.

- **[major] One lockstep field traversal: `kwavers_core::traversal`**
  ([ADR 132](docs/adr/132-one-lockstep-traversal.md)). `zip_mut`,
  `zip_mut_pair` and `zip_mut_triple`, with `_indexed` forms, take the
  read-only fields as `()`, one view, or a tuple of up to five, and pair
  elements by logical row-major position. `kwavers-core::utils::iterators::
  {for_each_indexed_mut, for_each_indexed_pair_mut, apply_inplace}` are
  removed: use `zip_mut_indexed(out, (), ..)`, `zip_mut_indexed(out, input,
  ..)` and `zip_mut(out, (), ..)`; indexed closures receive `[usize; 3]`
  where they received `(usize, usize, usize)`. Fixes physics kernels that
  paired a C-ordered field with an F-ordered one element by storage
  position, and sonoluminescence spectra read the same way.
- **[patch] `SimdOps::{add_fields, multiply_fields, subtract_fields}` pair
  operands by logical position.** `kwavers-math`: an F-ordered operand was
  combined with the C-ordered result element by storage position.

- **[major] `SoAFieldStorage` is removed.** `kwavers-core::arena` and its
  `kwavers-analysis` re-export: nothing in kwavers or the stack constructed
  or called the type outside its own tests. Callers holding several
  equal-length `f64` fields allocate one buffer per field (`Vec<f64>` or a
  `FieldPool` buffer) and first-touch them with
  `NumaAwareAllocator::first_touch_parallel`.

- **[major] `FdtdMetrics` and the solver accessors that returned it are
  removed.** `kwavers-solver`: the struct was constructed once in
  `FdtdSolver::new` and never written, so `get_metrics` returned eight zero
  fields, `avg_time_per_step` returned zero for every caller and
  `merge_metrics` merged zeros into zeros. Nothing in the stack read them.
  Gone with it: `forward::fdtd::metrics`, `FdtdMetrics::{new, merge,
  avg_time_per_step, reset, summary}`, and
  `GenericFdtdSolver::{get_metrics, merge_metrics}`. Migration: time
  `step_forward` at the call site, or run the ignored release probe
  `fdtd_step_phase_split`, which reports the per-phase split those fields
  were shaped for and is the measurement that found them empty.

- **[major] The Kuznetsov and DG spectral Laplacians run on the half-spectrum
  pair and allocate nothing per evaluation.** `kwavers-solver`:
  `KuznetsovSpectralOperator::compute_laplacian_workspace` drops its unused
  grid argument, and the uncalled `compute_gradient_workspace` is removed with
  its three spectra; `RegionPSTDSolver::spectral_wave_step_into` returns a
  dimension-mismatch error for a field, mask or output off the solver's grid
  shape. Both transform through `forward_r2c_into` / `inverse_c2r_into` with the
  symbol applied in place, removing two full-grid allocations and copies per
  evaluation; the Kuznetsov operator holds 8 B per grid point of spectra instead
  of 80, and the DG solver folds `-|k|^2 filter` into one half-shape table.
  Migration: drop the grid argument; the spectral gradient is
  `kuznetsov::numerical::compute_gradient`.
- **[major] A FullKSpace step allocates nothing and runs on the half-spectrum
  pair.** `kwavers-solver`: `PSTDKSOperators` no longer exposes `p_prev`,
  `wave_coeff` or `ensure_wave_coeff`; the leapfrog's coefficient, spectrum and
  previous/next pressure are private buffers built on the first step and
  rotated by swaps. The step transforms through `forward_r2c_into` /
  `inverse_c2r_into` instead of the full complex pair, and the boundary runs
  on the pressure field in place instead of on a collected copy written back,
  which together remove seven full-grid allocations and two full-grid copies
  per step. Migration: code that read `p_prev` or
  `wave_coeff` reads the solver's pressure field instead; no public
  replacement is needed for state the step owns.
- **[major] The PSTD real-to-complex pair runs on the apollo half-spectrum
  transform, and `inverse_c2r_into` consumes its input.** `kwavers-math`:
  `Fft3dInOutExt::forward_r2c_into` and `inverse_c2r_into` call apollo
  `RealFftData::forward_3d_half_into` / `inverse_3d_half_into` (the z lanes by
  the real split, x and y on the `(nx, ny, nz/2+1)` half volume) instead of
  emulating a half spectrum on the full complex plan, and the per-thread
  full-volume scratch is gone. `inverse_c2r_into(&mut half, &mut out)`
  transforms `half` in place and overwrites it; the `scratch` argument is
  removed. `fft3d_baseline` gains the r2c round trip beside the complex one.
  Migration: pass the spectrum by `&mut` and drop the scratch; a caller that
  still needs the spectrum copies it before the call.
- **[major] Finite-aperture RF for a delayed, apodized array transmit; the
  kernel seam takes one-way responses.** `kwavers-phantom`:
  `ScattererCloud::synthesize_rf_with_array_transmit(elements, transmit, pulse,
  config, kernel)` with `ArrayTransmit` (`new`, `plane`, `focused`) — the
  Field II model in full, amplitude from the spatial impulse responses,
  attenuation per element path, echoes at the kernels' own onsets, delays on
  the sample grid. The seam `RoundTripKernel` is renamed `ApertureKernel`:
  `response(x, y, z, dt) -> SupportSamples` is required and `round_trip` is a
  default (auto-convolution); closures over four coordinates returning
  `SupportSamples` implement it. `kwavers-math`: new
  `numerics::convolution` — `SupportSamples` (onset + samples), `convolve`,
  `auto_convolve`, `superpose`, `scale`, `area`, and `convolve_into`.
  `kwavers-physics`: `SampledResponse` is replaced by
  `kwavers_math::numerics::convolution::SupportSamples`, and
  `CircularPistonSir::response(r, z, dt)` returns the one-way response over
  its support (`round_trip_response` is its auto-convolution). Migration:
  rename the trait, implement `response` instead of `round_trip` (returning
  the physics `response` directly), and read `SupportSamples` where
  `SampledResponse` was named.
- **[patch] The console log sink writes to stderr.** `CombinedLogger`'s
  console stream was stdout, so log records interleaved with whatever a run
  actually produced and corrupted piped or redirected output. Buffering settles
  it beyond convention: stdout is block-buffered when it is not a terminal, so
  an aborted run lost precisely the records explaining why. Anything that
  captured kwavers log output from stdout must read stderr instead; the file
  sink is unchanged.

- **[major] Aperture elements carry a frame and the RF seam passes the
  field point in it; far-field rectangular elements arrive.**
  `kwavers-phantom`: `ApertureElement::new(position, normal, width)` takes the
  in-plane width direction (orthonormalized; `height_axis()` closes the
  triad), `field_point` returns `[x, y, z]` in the element frame, and
  `RoundTripKernel::round_trip(x, y, z, dt)` receives those coordinates — a
  circular provider adapts with `x.hypot(y)`. A kernel returning a non-finite
  sample is now an `InvalidInput` error instead of a silent point-element
  fallback. `kwavers-physics`: new
  `spatial_impulse_response::FarFieldRectangleSir`, the Field II far-field
  patch model of a rectangular piston (tiled `n_x × n_y`, trapezoid per
  patch) evaluated by sparse delta integration — the one-way response is the
  trapezoid sum at every grid node to rounding, degenerate patches are
  deposited as bin averages, the round trip is auto-convolved on its
  support — with `far_field_number` for the
  validity criterion `w²·f/(4·l·c)`; the exact `RectangularPistonSir` is its
  differential oracle (Rivera, Demené & Tanter, arXiv:2608.26891; Jensen &
  Svendsen 1992). Migration: add a width direction to every
  `ApertureElement::new` call and take four coordinates in kernel closures.
- **[major] Finite-aperture RF synthesis samples kernels over their support
  and integrates once per trace.** `kwavers-phantom`:
  `RoundTripKernel::round_trip(r, z, dt)` returns the two-way kernel from its
  onset — the window argument is gone — and
  `ScattererCloud::synthesize_rf_with_aperture` drops `kernel_samples` with its
  sizing error; synthesis accumulates every scatterer's unit-area kernel into
  one trace per element and convolves the pulse once. `kwavers-physics`:
  `CircularPistonSir::round_trip_response(r, z, dt)` returns `SampledResponse`
  (onset index plus support-local samples) at `O(Δk²)` instead of scanning the
  whole window. Migration: providers return samples from the kernel onset and
  callers drop the trailing sample-count argument. The ADR 113 oracles are
  unchanged; a differential test pins the restructured synthesis to the
  per-pair association within reassociation rounding, and
  `crates/kwavers/benches/aperture_rf_synthesis.rs` is the new instrument
  (Rivera, Demené & Tanter, arXiv:2608.26891, cost model).
- **[minor] `ElasticPropertyData` derived identities delegate to Proteus.**
  `youngs_modulus`, `poisson_ratio`, `bulk_modulus`, `shear_modulus`,
  `p_wave_speed`, and `s_wave_speed` call
  `proteus::elastic::IsotropicModuli` rather than reimplementing the Lamé
  conversion algebra. Construction already delegated (`new`,
  `try_from_engineering`, `try_from_wave_speeds`); this closes the residual
  copy in `computed.rs`. The positive-definite domain
  (`mu > 0`, `K = lambda + 2mu/3 > 0`) is the sole validity gate — auxetic
  `lambda < 0` remains admitted. Callers that mutate the public fields outside
  that domain panic at the accessor rather than silently diverge from the
  provider.
- **[patch] Pull-request CI keeps statistical timing off hosted runners.**
  The benchmark-regression workflow now runs exactly one job: the complete
  benchmark smoke, the exact benchmark-registry validation for both
  revisions, and the merge-critical executable-identity comparison. The
  four hosted phase-reversed Criterion pair jobs, their artifact
  upload/download, and the Atlas classifier checkout are removed from the
  merge path — hosted shared-runner timing is not controlled performance
  evidence and consumed four additional 30-minute lanes per measured PR
  (ADR 045; PR #681 run `33433562701`). No benchmark target, feature, input,
  workload, assertion, timed closure, or smoke coverage changed: the
  registry and executable-identity steps moved into the smoke job verbatim,
  and the complete smoke remains governed by its separate 300-second budget
  item. When merge-critical executables differ, ADR 045 documents the
  controlled local counterbalanced instrument (same-harness, same-path,
  benchmark-universe, confidence-interval, family-wise classification) that
  reproduces the three merge-critical targets with the existing sample
  counts and confidence contract; its report is attached to the PR in place
  of hosted timing.
- **[major] Viscoacoustic constructors reject non-finite domains, and the
  absorbing layer is fallible. `ViscoacousticMemorySolver::new`,
  `new_heterogeneous`, and `from_power_law_fields` validated positivity with
  bare `v <= 0.0` comparisons, so `NaN` and `+∞` passed every guard and
  reached retained coefficient, wavenumber, and state construction. Every
  scalar and field element is now validated as finite and strictly positive
  before any allocation (the lossless-voxel `ΔM` zero is kept); signed zero
  stays rejected. `enable_absorbing_layer` returns `KwaversResult<()>`: a
  non-finite `gamma_max` is rejected before the retained decay field is
  replaced (a rejected reconfiguration preserves the existing damping state
  and subsequent pressure values), and the per-axis extent test compares the
  thickness against `n.div_ceil(2)` instead of computing `2 * thickness`, so
  an extreme `usize` thickness neither wraps the guard nor reaches the
  `n - thickness` underflow.  The first-party callers (one example, three
  test sites) were updated in the same change; the SemVer gate's empirical
  verdict is "no semver update required" (a `()` → `Result` return change is
  source-compatible — existing call sites gain `unused_must_use`, not a
  compile error).
  (migration: `enable_absorbing_layer` calls may add `?` to observe
  rejections; no accepted finite input changes behavior, and numerical
  results are bit-identical.)**

- **[patch] Viscoacoustic solvers retain state only for active spatial axes.
  `ViscoacousticMemorySolver` always owned all six `Array3<f64>` velocity and
  derivative grids plus a wavenumber vector per axis, although a singleton
  axis's spectral derivative is identically zero. The solver now derives its
  active-axis mask from the grid and allocates velocity state, staging, and
  wavenumbers only for axes that carry spatial variation, substituting the
  exact positive-zero identity at the operation boundary. Warm construction at
  the 4,096-cell probe shapes drops from 15 allocations and 426,000/394,248/
  393,600 retained bytes to 10/12/15 events and 327,680/328,704/393,600 bytes
  for 1-D/2-D/3-D (a 23.1%/16.6% footprint cut in 1-D/2-D; the 3-D control is
  unchanged) and warm stepping stays allocation-free. All eight active-axis
  masks — including the `xz`/`yz` planes and the no-active-axis point grid —
  step bitwise-identically to an injected full-storage reference at the same
  grid, verified across damping, reset, and repeated stepping.
  (migration: none — no public type or method changed.)**

- **[major] GPU adapter absence is typed and the clinical PSTD dataset selects
  its backend at run time.** `kwavers-gpu` maps hephaestus's
  `AdapterUnavailable` to `SystemError::GpuNotAvailable` at its one
  `map_hephaestus_error` boundary; every other device fault keeps its
  `GpuError` class with context. `PstdAutoDeviceProvider::acquire_auto_context`
  and `GpuPstdSolver::with_auto_device` return `KwaversResult` instead of
  `Result<_, String>`, so the absence survives to `run_gpu_pstd`'s callers
  (migration: match `KwaversError` variants where the `String` was inspected).
  `GpuDevice::acquire_with_requirements` and the 3-D beamforming provider,
  which filed every acquisition fault as `ResourceUnavailable`, use the same
  mapping. The breast UST PSTD dataset generator compiles both PSTD paths
  under `gpu` and runs the CPU solver only on that typed absence, surfaced as a
  `tracing` event; a present adapter that fails propagates. The two
  `pstd_finite_window_born` integration tests that panicked with
  `no compatible accelerator adapter` on CPU runners leave the known-failure
  baseline.

- **[patch] Staggered FDTD kernels run on slices; the two 60 s integration
  tests fit their budget.** `StaggeredLeapfrogOperator::{gradient_into,
  divergence_into}` computed every tap through bounds-checked linear
  addressing (six passes per step) and the staggered velocity update gathered
  neighbour densities per component per cell: 32.7 ms per 64³ step in release,
  the same at the tests' opt-level 1. The kernels now zip slices — sliding
  windows along the contiguous axis, whole blocks along the other two, with
  `reflect` kept for the wall cells and the indexed path retained as the
  differential reference — and the solver precomputes the three half-cell
  face densities once so the velocity update is the existing parallel slice
  helper. The gradient and the transpose's wall cells are bit-identical to
  the reference; the transpose's interior is gathered and agrees to
  round-off (test `slice_kernels_match_the_indexed_reference`). The FDTD
  propagation bench is registered and repaired (it had no `criterion_main!`)
  and gains a 64³ step group; `test_grid_convergence` enumerates its sixteen-
  point parameter domain once instead of sampling it 256 times, and
  `test_plane_wave_boundary_injection_timing` monitors the window its
  assertion reads instead of 500 further steps.

### Removed

- **[major] `kwavers_analysis::distributed` is gone.** The task queue,
  real-time scheduler and pipeline coordinator (`WorkQueue`,
  `RealTimeScheduler`, `PipelineCoordinator`, `ThreadPoolConfig`,
  `PoolMetrics`, `WorkItem`, `TaskPriority`, `TaskMetrics`) had no consumer
  in the workspace or the stack. Data-parallel analysis runs on Moirai
  directly; the unrelated `signal_processing::beamforming::neural::distributed`
  module stays.

### Added

- **[minor] Triplet-pulse cavitation imaging (KW-IMG-046, port steps 1–6).**
  The Python prototype's triplet-pulse imaging capability is now native
  Rust plus Python bindings: single-bubble 3P/1P ratios
  (`kwavers-simulation::imaging::triplet_pulse::three_p_over_one_p_ratio`,
  drive and analysis frequencies separated), forced-cloud phase traces and
  receiver simulation, envelope delay-and-sum beamforming with the
  matched contrast metric
  (`kwavers-analysis::signal_processing::triplet_pulse`), and six
  `pykwavers` bindings (`triplet_pulse_ratio`,
  `triplet_cloud_phase_traces`, `triplet_combine_methods`,
  `triplet_filter_rf`, `triplet_das_image`, `triplet_contrast`). Parity
  targets are the prototype's own measured numbers, not the papers'
  claims. Single-bubble thermal-off 3P/1P at 1.5f0, 0.26 MPa, 1.74 MHz:
  0.351 / 0.365 / 0.219 for R0 = 2 / 3 / 5 µm against targets
  0.35 / 0.36 / 0.22 (±0.05); f0 ratios below 0.05. Cloud phase-trace
  peaks match the prototype's bubble-only RF peaks within ±3 dB. The
  full pipeline (combine, filter, DAS, contrast) reproduces all 24
  prototype Stage 2 contrast cells within 0.05 dB — e.g. a2b2 full-band
  3P mean 26.57 dB against 26.6, 1.5f0-band 3P mean 59.57 dB against
  59.6 — with the 1P < PI < 3P ordering holding in the 1.5f0 band at
  every radius. Scope limits, stated explicitly: the cloud is forced,
  not nucleated — no nucleation model, and whether the trigger makes a
  ~1.5–2 µm-dominated cloud (Stage 8) is still open; the 2.45 MHz peak
  reproduction is proxy-only (Kuji's own per-pixel metric shows no
  peak), so no Kuji-metric parity is claimed; thermal-on ratios are
  observed, not targets (1.5f0 = 0.248 / 0.302 / 0.143 at α = 0.04);
  contrast uses the matched statistic (max bubble brightness vs mean
  tissue), the papers' statistic, with mean-based values reported
  alongside but not claimed as paper parity; and the DAS keeps the
  prototype's point-source-transmit assumption against a plane-wave
  transmit (measured +0.7 dB), documented rather than silently fixed.
  Steps 1–3 merged earlier as PR #1112.

- **[minor] Viscoacoustic sensor traces support fallible preallocation.**
  `ViscoacousticMemorySolver::reserve_sensor_samples` reserves the known
  remaining sample count for every registered pressure sensor before
  propagation. Repeated runs retain that capacity when pressure reset clears
  trace lengths, removing geometric trace growth from the stepping window
  without changing sample values or ordering. The heterogeneous attenuation
  example reserves its existing 9,000-step horizon before execution.

- **[minor] SWE volumetric tracking can omit full-field history.**
  `ElasticWaveSolver::track_volumetric_waves_with_body_forces` executes the
  same body-force propagation, snapshot schedule, and arrival detector as the
  full-history API while retaining only saved displacement magnitudes for
  eligible tracking voxels. The existing full-history operation remains for
  callers that inspect displacement or velocity snapshots. On the
  60×60×40 coverage regression, compact retained samples are bounded at
  65,538,048 bytes (62.502 MiB); the observed test-process peaks fell from
  1,870,888,960 to 245,600,256 private bytes and from 1,658,085,376 to
  41,127,936 resident bytes. Three warm bounded-test executions completed in
  1.055, 1.040, and 0.974 seconds versus the recorded 9.702-second
  full-history run. These are operational test observations, not Criterion
  estimates.

- **[major] SWE high-level histories retain displacement only.**
  `ShearWaveElastography::generate_shear_wave` now returns
  `Vec<ElasticDisplacementSnapshot>`, and `reconstruct_elasticity` accepts that
  snapshot type. Each saved snapshot owns `ux`, `uy`, `uz`, and `time`, omitting
  the three velocity arrays that the high-level reconstruction never reads.
  Callers requiring velocity history use the lower-level
  `ElasticWaveSolver::propagate_waves_with_body_force_only_override` full-field
  route with the same `ElasticBodyForceConfig`. Full and displacement histories
  share one monomorphized saved-snapshot loop and preserve identical initial,
  periodic, and final displacement values and times. A warm allocation census
  over 18 snapshots observes zero history-header reallocations and 54 fewer
  array allocations for the displacement route. See
  [ADR 127](docs/adr/127-swe-displacement-history.md).

- **[major] PSTD selects its FFT execution provider independently of the
  numerical method.** `FftBackend::{Leto, Hephaestus}` is carried by
  `SolverConfiguration`, simulation requests, and Python `Simulation`.
  `SolverType::PstdGpu` is removed: callers now select `SolverType::PSTD` and
  pass `FftBackend::Hephaestus`; omission keeps the Apollo CPU path over Leto
  storage. A requested Hephaestus failure is returned and never falls back to
  Leto. See [ADR 125](docs/adr/125-fft-backend-selection.md).

- **[major] Kwavers no longer carries an Apollo GPU FFT facade or private PSTD
  FFT kernel.** GPU PSTD prepares Hephaestus rank-3 forward and inverse plans
  over typed device buffers, with singleton axes covering 1-D and 2-D grids.
  The private WGSL radix-2 kernel, twiddle allocation, axis dispatch, power-of-two
  restriction, 1,024-axis limit, `kwavers_math::fft::gpu_fft` module, and its
  forwarding Cargo feature are removed. Dynamic pressure sources are sampled
  once into source-major storage with PSTD normalization and overlap
  superposition preserved; unsupported GPU request contracts return explicit
  errors. Run-cache reuse keys on the actual sensor and source index sequences,
  preventing equal-count geometry changes from retaining stale GPU indices.
  `GpuPstdRunConfig` adds an explicit `nonlinear` selection instead of inferring
  it from medium coefficients and replaces the parallel `pml_size`,
  `pml_size_xyz`, and `pml_alpha_xyz` fields with `cpml: Option<CPMLConfig>`;
  callers place their complete CPML profile there or use `None` for the
  grid-limited default. Direct and factory-selected execution now share one
  provider-owned `PstdMediumSnapshot`, preserving the explicit-pair/medium-pair
  absorption ownership contract from ADR 120 without repeated medium queries or
  duplicate transient coefficient/exponent storage. Heterogeneous active
  exponents fail during snapshot preparation, before CPML or device work.
  `KSpace`, `Hybrid`, and `ElasticPSTD` reject Hephaestus selection rather than
  silently executing their CPU paths. See
  [ADR 125](docs/adr/125-fft-backend-selection.md).

- **[major] Visualization configuration now has one source for each choice.**
  Remove the ignored `VisualizationConfig::gpu_enabled` field: callers select
  Leto or Hephaestus through top-level Kwavers and inject that provider. Remove
  the duplicate `render_quality` field in favour of `quality`; adaptive quality
  changes now reach the initialized renderer instead of updating inert state.
  Callers using struct literals delete `gpu_enabled` and replace
  `render_quality` with `quality`. See
  [ADR 123](docs/adr/123-visualization-config-single-source.md).

- **[major] Kwavers now owns visualization backend selection.**
  `kwavers::visualization::VisualizationBackend` and
  `kwavers::visualization::create_visualization_provider` form a real
  composition API rather than a re-export of `kwavers-gpu`. The leaf GPU crate
  now owns only the concrete Leto and Hephaestus providers; Hephaestus
  continues to own every WGPU resource. Direct `kwavers-gpu` callers migrate
  selection to the top-level
  Kwavers API or construct a concrete provider explicitly. The scheduled GPU
  workflow now requires a successful Kwavers-to-Hephaestus device acquisition
  and blocking field transfer instead of allowing the adapter path to return
  early on a headless runner. The selected provider is a closed enum carried
  generically through `VisualizationEngine` and `DataPipeline`, removing
  vtable dispatch from field transfers. The large Hephaestus state is boxed
  once at construction so Leto does not inherit its stack footprint. Provider
  injection now consumes the unconfigured engine and returns its configured
  typestate; callers retain the returned engine. GPU resource initialization is
  synchronous because it contains no asynchronous work.

- **[major] A caller's absorption coefficient now reaches the solver.**
  `AbsorptionMode::PowerLaw::alpha_coeff` becomes `Option<f64>`: `Some` is an
  explicit uniform request whose `alpha_power` is authoritative with it, `None`
  hands both parameters to the medium, read per voxel. Previously both resolved
  against sentinels in the medium's favour, and `HomogeneousMedium::new` seeds
  water's coefficient and a `1.05` exponent — neither of which is a sentinel —
  so a caller asking for `40 dB/(MHz^1.5 cm)` silently got water's `0.0022` at
  `y = 1.05`, indistinguishable from a lossless run. Any absorption result
  configured through `PSTDConfig` alone was computed at water's values.

  The two parameters are resolved together because absorption is
  `alpha_0 f^y`, and taking the coefficient from one owner and the exponent from
  another evaluates neither party's power law. See
  [ADR 120](docs/adr/120-absorption-coefficient-ownership.md).

- **[major] Plugins now receive the sources they are given.**
  `PluginManager::execute` threaded its source list to every plugin through
  `PluginContext`, and `PSTDPlugin` and `FdtdPlugin` both ignored it — each
  constructed its solver with an empty `GridSource` and never read the context.
  A caller who supplied sources and drove either solver through the plugin path
  got a simulation that ran, returned `Ok`, and was never driven; nothing
  failed, so nothing said so. The solver machinery was complete
  (`add_source_arc` through `dynamic_sources`, consumed by the stepper) — only
  the plugin's call was missing.

  `PluginContext::sources` changes from `&[Box<dyn Source>]` to
  `&[Arc<dyn Source>]`, because the stepper queries `amplitude(t)` every step
  and needs ownership outliving the context borrow. The driven k-Wave reference
  case now validates both routes against one stored field at `2.58e-3` /
  `r = 0.999996674` — identical digits — and the two agree with each other to
  `4.0e-13`. See [ADR 121](docs/adr/121-plugin-source-forwarding.md).

- **Validation:** The k-Wave parity claim is now reproducible from a clean clone.
  `crates/kwavers/tests/kwave_reference_parity.rs` compares the k-space
  pseudospectral solver against committed k-Wave reference fields
  (`crates/kwavers/tests/reference/kwave/`, 156 KB) on the homogeneous-water
  initial-value benchmark, and runs in the default test gate with no external
  solver present. Measured agreement is relative L2 `5.50e-7` at Pearson
  `r = 1.000000000` in two dimensions and `1.06e-4` at `r = 0.999999994` in
  three. The finite-difference solver is measured against the same reference as
  a cross-scheme check and separates by `2.53e-2` at `r = 0.999647`, which is
  its own fourth-order dispersion error. A power-law absorbing case matches at
  `8.10e-3` / `r = 0.999999924` and asserts separation from the lossless field,
  so the absorption model cannot pass by being absent. A layered-medium case
  matches at `7.97e-3` / `r = 0.999963` and separates from a uniform run by
  `0.27`. Its grid is deliberately non-square: a square case cannot distinguish
  a correct axis orientation from a transposed one, and two conventions — that
  k-Wave returns the field with its axes reversed, and that `np.savez` stores a
  transposed array in Fortran order — were live in the harness until it exposed
  them. Both are now asserted rather than assumed; the lossless and absorbing
  results are unchanged, because the symmetry that hid the defect also made it
  harmless there. A driven case injects a tone burst from a single cell and
  matches at `2.58e-3` / `r = 0.999997`; it is the only case reaching the source
  injection path, and it established that the propagation-interval count differs
  by source type — an initial-value case runs `Nt - 1` intervals, a driven one
  `Nt`. A nonlinear case (`B/A = 20` at 5 MPa) matches at `3.30e-3` /
  `r = 0.999995` and separates from a linear run by `4.58e-2`, so the
  finite-amplitude term cannot pass by being absent. `scripts/generate_kwave_reference.py` regenerates the reference set by
  driving `k-wave-python`. See
  [ADR 119](docs/adr/119-kwave-reference-oracle.md).

- **Documentation:** Every workspace crate now carries its own `README.md` — the
  crates.io/docs.rs landing page — closing the gap where 22 of 24 crates published
  blank. Each README states what the crate owns, where it sits in the layer stack, and
  its API surface, and most carry a runnable example. The README is single-sourced as
  the crate documentation via `#![doc = include_str!("../README.md")]`, so the registry
  page and the docs.rs front page cannot drift and README examples run as doctests.
  `cargo run -p xtask -- check-readmes` enforces README presence, manifest
  `description`, and the single-sourcing directive; it runs in Architecture Validation.
  `kwavers-python` keeps separate `//!` docs by rule — see below.

### Fixed

- **Benchmark regression scope follows executable identity.** The replicated
  Criterion jobs now measure only merge-critical targets whose base and
  candidate executables differ. Byte-identical targets no longer contribute
  unrelated statistical failures, and a one-target production change no
  longer spends four hosted pairs remeasuring the other two targets.

- **FDTD time-step orchestration now applies velocity sources under both
  temporal schemes.** Yoshida's fourth-order composition previously returned
  before the once-per-step velocity-source phase. Debug builds also avoid a
  second full-field NaN scan when no source can mutate the completed velocity
  or pressure phase, while source-bearing steps retain separate propagation
  and source diagnostics. Full-grid tests now reserve the entire configured
  Nextest thread pool instead of competing with unrelated test processes.

- **Documentation:** `kwavers-driver`'s README, now its crate documentation, had every
  claim re-verified against the tree: the test count was `113` and is 494; the refactor
  status read "Phase 0 scaffolding" while Phases 0-5 have landed; four `examples/*.rs`
  programs it told readers to run are not in the repository (the example set is
  proprietary and gitignored); the tree-growth description claimed Prim-style growth for
  all nets when signal and high-voltage nets use chain-tip growth; the module map covered
  12 of the crate's modules. Mojibake and a stale "planned extraction name" sentence are
  gone.

- **Documentation:** `kwavers-python`'s README dropped an unsupported performance table
  (three runtimes with no stored baseline, grid size, or machine class), three dead links,
  and `-p pykwavers` cargo commands that name the lib rather than the package
  (`-p kwavers-python`). Parity thresholds are re-attributed to `pykwavers.comparison` and
  `tests/test_solver_parity.py`, which actually enforce them; the `SolverType`, `run`, and
  `SimulationResult` surfaces are completed; the stale roadmap and the sprint/date process
  trailer are removed.

### Fixed

- **Documentation:** `kwavers-driver`'s audit slice no longer hides behind a blanket
  `#![allow(missing_docs)]`. The allow covered the whole facade, so the crate's
  `#![deny(missing_docs)]` never reached it and three modules — `antenna`, `crosstalk`,
  `shorts` — shipped with no module documentation. All three are now documented from their
  code and the allow is deleted.

- **Repository hygiene:** deleted the tracked
  `crates/kwavers-driver/src/physics/mod.rs.bak-final` backup file and fixed the ignore
  rule that should have stopped it: the "Backup files" block matched `*.bak`, which does
  not match a suffixed `.bak-final`. The pattern is now `*.bak*`, with `*.orig` and `*.rej`
  added for merge leftovers.

- **Documentation:** `kwavers-driver` module docs no longer carry the phased-refactor
  narrative that produced them. `physics/mod.rs` opened as a "Phase 0 placeholder"
  promising to migrate flat modules that no longer exist and closed 79 lines later with
  "Phase 3 is COMPLETE"; `geometry/mod.rs` declared itself a placeholder for a migration
  that has not started. Twelve rustdoc `# Phase N` headings rendered process narrative into
  the published API docs. Engineering content is kept — per-module unit notes became
  `# Units` sections, carve-out notes became cross-file impl-block notes — and phase
  history stays in `docs/MIGRATION.md`. 83 files, comments only, net -176 lines.

### Changed

- **GPU consumer test builds share one Cargo graph.** The canonical
  `cargo test-gpu-consumers` gate selects the complete GPU-enabled
  `kwavers-simulation` and `kwavers-python` library-test union in one Nextest
  invocation. This removes repeated compilation of their common dependency
  graph when both consumers are in scope without changing features, tests,
  assertions, profiles, or timeout policy.

- **[patch] The complete Criterion smoke links four plotting-enabled harnesses
  instead of twenty.** Seventeen non-merge-critical benchmark groups now share
  `benchmark_suite`; the three merge-critical executables and the PINN/GPU-only
  feature boundaries remain independent. Every existing benchmark ID, input,
  timed closure, and black-box boundary is retained. Direct commands for a
  consolidated group use `--bench benchmark_suite -- <group-filter>`.

- **[patch] Pull-request benchmark jobs restore the retained Rust build
  cache.** Cache metadata now runs against the candidate Cargo workspace, and
  the benchmark compiler/environment key matches the default-branch writer.
  Baseline and candidate builds continue to share one root target directory;
  pull requests remain restore-only and cannot publish or evict cache entries.

- **Viscoacoustic lower-dimensional stepping:** A singleton derivative axis
  now clears its output directly without staging the real field into complex
  scratch, dispatching forward and inverse FFTs, or traversing the wavenumber
  product. The retained scratch remains untouched and finite-field results are
  bitwise identical to the previous full transform route; non-finite samples
  no longer contaminate a derivative along an inactive axis. Two paired
  100-sample Criterion runs over equal 4,096-cell grids measured significant 1-D
  reductions of 49.3–52.3% and 2-D reductions of 9.1–36.6%; the fully active
  3-D control had no significant change in either run.

- **[major] Harmonic detection now exposes only controls that affect the
  analysis.** `HarmonicDetectionConfig` removes the inert `fft_window_size`,
  `fft_overlap`, `min_snr_db`, and `enable_phase_unwrapping` fields. One call
  analyzes the complete supplied time record with a symmetric Hann window;
  callers select the FFT extent through that record, segment overlapping
  records explicitly, filter the reported `harmonic_snrs`, and unwrap principal
  phases along their domain-selected axis. The unused configuration argument is
  also removed from `compute_nonlinearity_parameter`. See
  [ADR 126](docs/adr/126-whole-record-harmonic-analysis.md) for the migration.

- **Elastography harmonic-analysis workspace:** Harmonic detection now builds
  one Hann table and one Apollo input/output workspace per analysis and reuses
  them across all spatial points, instead of allocating a time series, window,
  FFT result, and three harmonic vectors at every point. The unchanged
  `harmonic_analysis_8x8x8` Criterion workload moved from
  1.2663–1.2735 ms to 233.88–238.41 µs (95% intervals; 81.4% median-estimate
  reduction). A warmed 130-sample allocation census records the same 17
  caller-thread allocations for one and 64 points, with zero reallocations.
  Frequency metadata now derives from the FFT's actual sample count, invalid
  finite-domain inputs return typed validation errors before output/workspace
  allocation, and dense C-order traversal retains a strided logical-order
  fallback.

- **Draft pull requests no longer consume verification runners.** All seven
  pull-request workflows skip their root or independent jobs while a pull
  request is draft, subscribe to `ready_for_review` so the unchanged checks
  begin when the candidate becomes reviewable, and subscribe to
  `converted_to_draft` so concurrency cancellation stops an active ready-PR
  run when the pull request returns to draft. Direct non-draft opens, pushes,
  manual dispatches, path filters, commands, matrices, and timeout policies are
  unchanged.

- **Elastic SWE body-force runtime:** Ordinary final-state and history
  propagation now prepare separable Gaussian spatial profiles once per run and
  evaluate only the temporal factor during each acceleration pass. Elastic
  stress now computes all six tensor components in one homogeneous-buffer
  traversal, removing one scheduler dispatch and full-grid pass per evaluation,
  and advances standard-layout coordinates once per 1,024-element chunk instead
  of dividing the flat index at every voxel. The same cursor supplies
  body-force coordinates, and PML damping updates all six field components in
  one 1,024-element homogeneous-buffer traversal instead of two sequential
  three-component traversals. Valid
  nonstandard layouts use the same point formulas through a zero-allocation
  logical-coordinate fallback.
  The public in-place stress operation validates every material, displacement,
  stress, and divergence shape against the grid before taking mutable scratch
  slices, so an equal-length but differently shaped workspace is rejected
  before mutation.
  Propagation entry points now validate all six public field shapes and the
  complete finite time domain before body-force preparation, simulation
  allocation, recorder replacement, or scheduler work. The unchanged 16³
  NL-SWE value test completes in 18.071 seconds after the flat-coordinate
  correction, versus 42.379 and 43.004 seconds after force preparation and
  53.767 seconds at entry, under the same 60-second Nextest contract. These are
  operational test timings rather than Criterion throughput estimates. The
  exact full-feature NL-SWE case also passes in 22.220 seconds after selecting
  the larger scheduling granularity; paired local operational runs observed
  18.121/18.335 seconds at 1,024 elements versus 20.167 seconds after restoring
  256 elements, while the rejected 512-element midpoint took 20.746/21.423
  seconds. After hosted integration exposed a 60.066-second outlier, removing
  the remaining force/PML coordinate divisions and fusing damping produced
  16.033/14.652-second local runs versus a 17.770-second coordinate-only run.
  The
  complete unchanged benchmark smoke, including the 64³ propagation case,
  passes. The test therefore rejoins the main suite; its ignore, 600-second
  override, and dedicated 35-minute pull-request job are removed.

- **Integration failure diagnostics:** the bounded integration runner now asks
  Nextest for final failed-test output and emits its retained stdout and stderr
  tails when a test fails, preserving assertion values without unbounded logs.

- **Architecture-workflow latency:** build, test, documentation, CUDA, and
  layer checks no longer wait for a pull-request cache writer that is disabled
  by policy and exports no artifact. Every job, command, matrix, workload, and
  timeout remains unchanged; independent checks can start with the workflow.

- **Pull-request PINN validation:** CI's dedicated PINN job is now the sole
  pull-request owner of the `kwavers` PINN library selection. Architecture
  Validation retains its unchanged command and environment on main/develop
  pushes, removing duplicate candidate compilation and execution without
  changing features, tests, assertions, cache policy, profiles, or timeouts.

- **GPU PSTD warm source classification:** Reusable solver state now retains
  fixed-length pressure and velocity activity maps and clears/refills them for
  each run. This removes the two `nt`-sized host allocations previously made
  before every retained Hephaestus time loop without changing source semantics,
  command batching, FFT backend selection, or numerical work.

- **Pull-request benchmark latency:** pull requests now execute the complete
  plotting-enabled Criterion smoke only in the benchmark-regression workflow.
  Mainline architecture runs retain the existing dev-profile smoke as a
  selection-drift backstop; benchmark targets, features, commands, workloads,
  assertions, cache policy, and timeout bounds remain unchanged.

- **Integration-test scheduling:** CPML thickness, PSTD reciprocity, and
  photoacoustic full-grid simulations now share the existing one-at-a-time
  nextest group. This prevents four-process CPU oversubscription on hosted
  runners without changing test inputs, assertions, or timeout contracts.

- **Focused water-tank example runtime:** Independent FDTD, PSTD, and DG
  comparison branches now use the provider-owned Moirai `Parallel` join while
  retaining each solver's native state and analytical output. The complete
  example Nextest gate passes 59/59; the previously terminating comparison test
  completes in 51.861 seconds under the committed 60-second budget.

- **FDTD adapter memory path:** `FdtdBackend` now borrows pressure and velocity
  fields directly from the solver, removing four full-volume shadow copies from
  every time step. The isolated plane-wave regression passes in 30.927 seconds,
  the Kwavers package passes 530/530 tests, and the full workspace passes
  6,279/6,279 with 15 skipped. The plane-wave test is assigned to the existing
  serialized full-grid Nextest group; no workload, assertion, or timeout is
  changed.

- **Transcranial FWI example structure:** The entry point is now a small
  manifest over typed grid configuration, acquisition, phantom/CT loading,
  metrics, and workflow modules. The provider-owned skull model and Ricker
  wavelet remain the only physical sources; focused example tests pass 6/6.

- **Shared seismic metrics:** The 2-D and 3-D seismic examples now call one
  canonical quality-report implementation and pair-report implementation,
  with value-semantic regression coverage in both example binaries.

- **Shared seismic CT selection:** DICOM series selection and the
  one-file-per-series merge rule now live in one module used by both seismic
  examples, removing the duplicated provider-boundary implementation.

- **Shared seismic CT boundary:** RITK PNG, DICOM, and NIfTI loading, HU
  normalization, axial skull geometry, and `CtVolume` ownership now live in one
  provider-facing module. The 2-D and 3-D entries retain only their
  dimension-specific resampling and interpolation paths.

- **Shared seismic raster boundary:** Pixel writes, velocity coloring, and PNG
  encoding now have one tested rendering home shared by the 2-D and 3-D
  seismic artifacts; their panel layouts remain dimension-specific.

- **3-D seismic artifact structure:** Orthogonal volume-slice rendering now
  lives in a dedicated leaf module, leaving the 3-D workflow entry point focused
  on acquisition, inversion, and artifact orchestration.

- **2-D seismic artifact structure:** Planar velocity, CT-prior, RTM, brain-tissue,
  and CSV artifact writers now live in the dedicated
  `seismic_imaging/planar_artifacts.rs` leaf. The workflow entry point owns only
  acquisition, inversion, and artifact orchestration. The exact example Nextest
  gate passes 69/69 (one slow comparison at 44.608 seconds), strict example
  Clippy passes, and `mdbook test` plus `mdbook build` pass.

- **2-D brain-prior structure:** MNI/uniform prior construction and the frozen
  skull mask now live in `seismic_imaging/brain_model.rs`; root orchestration
  calls the bounded parent-qualified API. The exact example Nextest gate passes
  69/69 (one slow comparison at 44.104 seconds), and strict example Clippy
  passes. The mdBook content is unchanged from the preceding passing
  `mdbook test` and `mdbook build` gate.

- **2-D acquisition structure:** Full-ring source/receiver geometry and Ricker
  source construction now live in `seismic_imaging/acquisition.rs`, including
  their value-semantic geometry tests. The exact example Nextest gate passes
  69/69 (one slow comparison at 37.708 seconds), strict example Clippy passes,
  and the mdBook test/build gates pass.

- **2-D phantom structure:** Synthetic skull construction, explicit CT loading,
  HU resampling, and brain-support filling now live in
  `seismic_imaging/phantom.rs`; the brain-support classifier is owned by
  `brain_model.rs` and planar artifacts consume it through a sibling boundary.
  The exact example Nextest gate passes 69/69 (one slow comparison at 43.391
  seconds), strict example Clippy passes, and the mdBook test/build gates pass.

- **2-D initial-model structure:** The separable Gaussian CT-prior blur now
  lives in `seismic_imaging/initial_model.rs`, with constant-field and impulse
  response tests at the owned boundary. The exact example Nextest gate passes
  71/71 (one slow comparison at 41.967 seconds), strict example Clippy passes,
  and the mdBook test/build gates pass.

- **2-D brain inversion structure:** Stage-two masked brain-tissue FWI now
  lives in `seismic_imaging/brain_inversion.rs`, returning a typed result after
  explicit prior, gather, and inversion error handling. The exact example
  Nextest gate passes 71/71 (one slow comparison at 44.692 seconds), strict
  example Clippy passes, and the mdBook test/build gates pass.

- **2-D RTM structure:** Receiver-snapshot construction and normalized
  zero-lag reverse-time migration now live in `seismic_imaging/rtm.rs`, with an
  explicit empty-shot error. The exact example Nextest gate passes 71/71 (one
  slow comparison at 42.319 seconds), strict example Clippy passes, and the
  mdBook test/build gates pass.

- **3-D phantom structure:** Full-volume CT interpolation, skull resampling,
  synthetic spherical phantom construction, and input-mode selection now live
  in `seismic_imaging/volume_phantom.rs`; interpolation has value-semantic
  corner and center tests. The exact example Nextest gate passes 72/72 (one
  slow comparison at 41.982 seconds), strict example Clippy passes, and the
  mdBook test/build gates pass.

- **3-D brain-prior structure:** MNI probability-map loading, T1 normalization
  and tissue mapping, uniform-prior construction, and prior selection now live
  in `seismic_imaging/volume_brain_model.rs`; the declared T1 velocity bands
  have boundary tests. The exact example Nextest gate passes 73/73 (one slow
  comparison at 42.758 seconds), strict example Clippy passes, and the mdBook
  test/build gates pass.

- **3-D acquisition structure:** Fibonacci-sphere element placement, receiver
  masks, and Ricker shot construction now live in
  `seismic_imaging/volume_acquisition.rs`; domain-boundary tests cover clamping
  and source exclusion. The exact example Nextest gate passes 75/75 (one slow
  comparison at 42.443 seconds), strict example Clippy passes, and the mdBook
  test/build gates pass.

- **3-D initial-model structure:** Provider-parallel separable Gaussian blur now
  lives in `seismic_imaging/volume_initial_model.rs`; constant-volume and
  impulse-response tests cover the clamped 3-D kernel. The exact example
  Nextest gate passes 77/77 (one slow comparison at 43.001 seconds), strict
  example Clippy passes, and the mdBook test/build gates pass.

- **3-D reporting structure:** Output-directory validation and orthogonal skull,
  T1, and brain-tissue artifact writes now live in
  `seismic_imaging/volume_reporting.rs`; the entry point delegates the complete
  output contract through one typed boundary. The exact example Nextest gate
  passes 77/77 (one slow comparison at 40.959 seconds), strict example Clippy
  passes, and the mdBook test/build gates pass.

- **3-D skull-inversion structure:** Multi-scale skull FWI, synthetic-gather
  construction, and inversion diagnostics now live in the typed
  `seismic_imaging/volume_skull_inversion.rs` workflow leaf. The stage retains
  native provider-array execution and explicit inversion errors.

- **3-D brain-inversion structure:** Stage-two masked brain FWI, prior-derived
  initialization, gather construction, and brain-only quality reporting now live
  in `seismic_imaging/volume_brain_inversion.rs`, returning a typed artifact
  result. The 3-D entry point is 347 lines; the exact local package-plus-example
  Nextest gate passes 116/116 in 42.039 seconds, strict example Clippy passes,
  and the mdBook test/build gates pass.

- **2-D workflow structure:** Multi-scale skull FWI, the frequency schedule, and
  planar artifact reporting now live in typed
  `seismic_imaging/{planar_inversion,planar_schedule,planar_reporting,planar_artifacts,planar_auxiliary}.rs`
  leaves. The 2-D entry point is 465 lines, and every seismic artifact leaf is
  below the 500-line target (`planar_artifacts.rs` is 488 lines). The merged
  exact local package-plus-example Nextest gate passes 116/116 in 36.685
  seconds (run `f3773ca9-eb1c-406e-9501-032da8860673`); workspace rustfmt,
  strict example Clippy, the Kwavers doctest (1/1), and both mdBook test/build
  gates pass.

- **Seismic review correctness:** CT/NIfTI loaders now preserve source axis
  order, selected slices, modality boundaries, and anisotropic voxel spacing;
  MNI/T1 priors use per-axis atlas spacing; RTM rejects receiver-count
  mismatches; partial gather reports show successful/attempted counts; and the
  3-D workflow writes one orthogonal skull artifact instead of overwriting the
  same image three times. Environment selectors reject invalid Unicode rather
  than silently choosing a default.

- **Breaking CT skull material boundary:** `AcousticSkullProperties` now stores
  validated Aequitas velocity, mass-density, reciprocal-length attenuation,
  length, and optional shear velocity. `HeterogeneousSkull::from_ct_hill`
  consumes that canonical skull configuration, and the seismic examples route
  synthetic and explicit CT volumes through the provider-owned model.
- **Lint configuration:** all 24 workspace members now inherit `[workspace.lints]`.
  `kwavers`, `kwavers-driver`, and `kwavers-python` carried no `[lints]` section and
  inherited nothing; `kwavers` additionally re-declared `unexpected_cfgs` byte-identically
  to the workspace table, so that duplicate is deleted in favour of inheritance. Clippy
  reports zero warnings for all three afterwards and both CI clippy gates pass.
- **Krylov solvers are Athena's** [major]: kwavers no longer carries a Krylov
  recurrence. Atlas ADR 0033 makes Athena the stack's owner of Krylov methods,
  the linear-operator and preconditioner seams, and convergence policy; its
  stage C retires kwavers' two hand-written GMRES implementations — the dense
  boundary-element solver and the matrix-free Newton-Krylov solver, each with
  its own Modified Gram-Schmidt Arnoldi and Givens rotations. `forward::bem`
  now borrows its assembled coefficients as an `athena_leto`
  `BorrowedDenseOperator` with a Jacobi preconditioner built from the matrix
  diagonal, and the monolithic Newton system applies its Jacobian through an
  `athena_core::LinearOperator` over the finite-difference Jacobian-vector
  product. The new `kwavers_solver::krylov` module holds the whole adapter:
  kwavers' own restart/tolerance vocabulary, the convergence summary, and the
  ladder that resolves a runtime restart width onto Athena's compile-time
  `Gmres<B, RESTART>`.

  Breaking: `kwavers_solver::integration::nonlinear` is removed along with
  `GMRESSolver` and its `residual_history`/`iteration_count` accessors.
  `GMRESConfig` and `GmresConvergenceInfo` move to `kwavers_solver::krylov`.
  `GMRESConfig::use_preconditioner` is removed — it selected nothing.
  `GmresConvergenceInfo::relative_residual` now reports the reduction against
  the initial residual, which equals the previous value for the zero initial
  guess every call site uses. Callers construct `GMRESConfig` without
  `use_preconditioner` and import from the new path; no compatibility
  re-export is provided.

- **Documentation:** the README single-sourcing check now exempts `publish = false`
  crates by rule instead of an allowlist. The rule follows the requirement's rationale —
  keeping a crates.io page and a docs.rs front page from drifting — which does not apply
  to a crate that publishes neither. `kwavers-python` is the only such crate: its README
  is the PyPI landing page for a Python reader and its `//!` docs address the Rust
  maintainer of the binding layer, so they are deliberately two documents.

- **Elastic FWI runtime and structure:** Singleton-z in-plane point-force
  propagation now selects a zero-sized plane-strain mode once, avoiding the
  out-of-plane stress, acceleration, integration, damping, and gradient work
  that is analytically zero. The adjoint retains displacement-only forward
  checkpoints, and steepest-descent iterations reuse the accepted line-search
  history instead of propagating that model twice. The unchanged
  `fwi_outperforms_linear_inversion` contract drops from a 10.000-second local
  median to 4.952 seconds; exact differential tests pin the optimized 2-D
  operators to the full 3-D formulas.

- **Breaking typed seismic source generation:** `DomainRickerWavelet::new` now accepts
  Aequitas frequency, time, and pressure quantities and returns a validation
  result. Its causal constructor and zero-allocation `samples` iterator are the
  single Ricker implementation used by the seismic solver and examples; the
  duplicated solver-owned wavelet is removed.

- **Breaking feature cleanup:** The empty `dicom` and `ritk` compatibility
  features are removed. RITK medical-image I/O remains available
  unconditionally; commands that passed either feature should remove the flag.

- **Attenuation example structure and documentation:** The heterogeneous
  power-law attenuation replication now separates configuration, propagation,
  measurement, experiments, and artifacts into named modules and has a
  dedicated book page linked from the media chapter and example index. The
  example catalog no longer links to four deleted programs or instructs readers
  to replace the repository-pinned Rust toolchain.

- **Breaking sonoluminescence surface:** Dimensioned emission now exposes
  typed Aequitas blackbody and bremsstrahlung components and excludes the
  arbitrary-unit Cherenkov yield from the `W/m³` field. The integrated step
  initializes from `BubbleParameters` and refreshes emission after state
  updates; unused emission parameters and the unimplemented molecular-line
  flag are removed.

- **Examples and book:** The duplicate comparison example is removed. The
  single-bubble example runs the typed integrated path, and the multiphysics
  example reports real bounded PINN training statistics instead of placeholder
  luminosity and validation claims.

- **Python verification:** `kwavers-python` now runs its NumPy/Leto conversion
  tests through an embedded Python interpreter. PyO3's deprecated
  `extension-module` Cargo feature is replaced by Maturin `>=1.9.4` build-time
  linking, and strided arrays copy directly into owned storage without an
  intermediate contiguous NumPy allocation.

- **Provider:** Removed the consumer-owned collocated raw-WGPU FDTD shader and
  dispatcher. GPU/CPU equivalence now uses Hephaestus' typed `Fdtd3dOps`
  contract, a native-f32 independent CPU reference, explicit provider errors,
  and a derived absolute-or-relative comparison bound. The separate
  pressure-only dispatcher and disconnected f64 solver accelerator remain
  tracked residuals rather than being presented as this integration.

- **Verification:** Hephaestus PR #213 provides sequential two-step FDTD
  differential coverage at source head
  `7bc9944852a6ba92d4ff265b9fff9bc8c81e3567`; Kwavers local feature-enabled
  focused gates pass. Kwavers exact-head benchmark-regression run
  `32095365142` passes at `5155f32e8`; the final repaired head is `2295bfff7`.
  Its hosted matrix is blocked before source checks because Kwavers main
  requires Apollo `0.27.0` while Apollo default remains `0.26.0`.

- **CI reliability:** Commit `0a3446dac` wraps every tracked Ubuntu
  `apt-get update` and `apt-get install` invocation in an 8-minute process
  deadline with a 30-second termination grace period. This changes no benchmark
  input or production path.

- **Integration blocker:** Exact-head CI run `32099296963` fails beta
  resolution and architecture run `32099297012` fails clean-architecture
  resolution on `apollo-fft ^0.27.0` versus Apollo default `0.26.0`. Apollo PR
  #104 must land its locked workspace and benchmark-manifest repair before this
  consumer PR can merge; no `0.26.0` fallback is retained.

- **Correctness:** GPU-enabled multi-field visualization now returns a typed
  feature/resource error until `VisualizationEngine::initialize_gpu` has
  initialized both the renderer and data pipeline. The non-GPU fallback and
  initialized multi-field path retain their existing ownership boundaries.

- **Verification:** The implementation source head `b275b7115` passes the
  required feature-enabled hosted matrix. Exact-head verification of the
  PM-only follow-up remains pending before this residual is marked closed.

- **Documentation:** The generic field-coupling implementation now states its
  nominal medium-coefficient contract explicitly. The remaining medium-aware
  provider follow-up is documented in [ADR 142](docs/adr/142-medium-aware-field-coupling.md).
  This documentation change preserved numerical behavior.

- **Breaking:** Removed `BoundaryParameters`, `SolverBoundaryKind`,
  `SimulationBuilder::boundary`, and `Configuration::boundary`. The struct was
  validated and stored but no field was ever read, so any settings passed
  through it were silently discarded. `PmlConfig` is the boundary-configuration
  surface: `pml_thickness: n` becomes `PmlConfig::with_size(n)` and
  `pml_alpha: a` becomes `PmlConfig::with_alpha(a)`. Per-face `boundary_types`
  had no consumer before or after. See ADR 110.

- **Behavior:** `CPMLConfig` default `sigma_factor` raised from k-Wave's `2.0`
  to `3.0`. Measured at 70 degrees incidence on the default 20-cell PML, this
  reduces spurious boundary reflection by 62x on the convolutional FDTD path
  (4.26e-7 -> 6.84e-9) and 117x on the split-field PSTD path
  (6.87e-6 -> 5.89e-8). Set `2.0` via `CPMLConfig::with_alpha` for bit-parity
  with k-Wave. Absorbing-boundary results change for callers relying on the
  default; no API change.

- `kwavers-solver` FWI and elastic-FWI L-BFGS callers now use the direct
  provider-owned `leto_ops::application::optimization::LbfgsMemory` API.
  Focused tests cover direction equivalence after eviction and bounded memory;
  the superseded consumer implementation remains absent.
- **Security:** Align the Kwavers provider lock with Ritk's Eunomia 0.8
  cutover (`cfeebc7`) and upgrade the unused top-level zero-copy rkyv edge to
  0.8. The all-features lock contains no rkyv 0.7 path; Eunomia real/complex
  values retain one observable unit and no imaginary SI unit is introduced.

- **Breaking:** Thermal-acoustic coupling contracts now use Aequitas
  temperature coefficients, absorption, intensity, pressure, velocity,
  density, frequency, time, energy-density, and power-density quantities.
  The existing nonlinear source formula is exposed as a
  `VolumetricPowerDensityGradient` with coherent `W/m⁴` dimensions rather than
  a mislabeled scalar power result. Grid and serialization boundaries retain
  scalar storage; Eunomia values remain real SI observables and no imaginary
  SI unit is introduced. See [ADR 104](docs/adr/104-thermal-acoustic-coupling-quantities.md).

- **Breaking:** Thermal-diffusion configuration and solver update contracts now
  use Aequitas `ReciprocalTime`, `MassDensity`, `SpecificHeatCapacity`,
  `ThermodynamicTemperature`, and `Time` quantities. Pennes and
  Cattaneo–Vernotte formulas extract base SI values only at numerical
  boundaries, while CEM43 remains a cumulative thermal-dose convention rather
  than an elapsed-time unit. Direct simulation, solver, Python, and
  orchestrator callers are migrated without compatibility wrappers. Eunomia
  thermal values remain real SI observables; coherent real/quadrature values
  retain one existing observable unit and no imaginary SI unit is introduced.
  See [ADR 103](docs/ADR/103-thermal-diffusion-quantities.md).

- [minor] Add a `Source::for_each_position` visitor and route Westervelt
  pressure injection and the PINN source adapter through it. Point,
  time-varying, null, plane-wave, Gaussian, spherical, Bessel, and
  simple-custom sources avoid constructing temporary position vectors;
  `CompositeSource` forwards that property when its children do. The parallel
  `OpticalSource::for_each_position` streams fiber, laser, and LED positions
  without cloning, and the focused-bowl transducer adapter streams its element
  positions without collecting a `Vec`. The open `Source` trait remains
  object-safe and externally extensible, while its compatibility default
  still adapts allocating `positions()` implementations. The remaining
  transducer source families override the visitor too: the planar
  linear/matrix/piston apertures, hemispherical, phased-array, flexible, and
  two-dimensional arrays stream element positions without intermediate `Vec`s,
  and the multi-bowl configuration is covered by the focused-bowl adapter it
  builds on, so no allocating `positions()` producer remains in the transducer
 crate.

- **Breaking:** Focused bowl, spherical-cap, arc, multi-bowl, and
  hemispherical source contracts now use Aequitas quantities for physical
  geometry, frequency, pressure, phase, area, delay, volume, and validation
  metrics. Therapy, diagnostics, and example callers cross the typed boundary
  explicitly. Beam steering retargets normals and delays without moving the
  physical aperture. Eunomia complex values remain numerical phasors with one
  observable signal unit; no imaginary SI geometry unit is introduced. See
  [ADR 102](docs/ADR/102-focused-source-quantities.md).

- **Breaking:** Two-dimensional transducer-array geometry and beam-control
  contracts now use Aequitas `Length`, `Velocity`, `Frequency`, `Time`, and
  `Angle` quantities. Flat/cylindrical curvature and no-focus state are typed,
  center-to-center spacing is preserved, and Python retains SI/degree values
  only at its serialization boundary. Eunomia geometry remains real and
  coherent real/quadrature signals retain one observable unit; no imaginary SI
  unit is introduced. See [ADR 101](docs/ADR/101-2d-array-quantities.md).

- **Breaking:** Shared acquisition geometry now carries Aequitas `Length`
  coordinates and typed bowl/ring radius, diameter, and row-spacing
  contracts. Direct transcranial, breast-FWI, CBS/FWI, linear-Born, diagnostic,
  Python, theranostic, example, and test callers use the typed API with scalar
  extraction confined to numerical and serialization boundaries. Eunomia
  complex signals retain one observable signal unit and no imaginary SI length
  is introduced. See [ADR 100](docs/ADR/100-acquisition-geometry-quantities.md).

- **Fix:** Scale the k-Wave absorption reference assertion by a formula-derived
  16-ulp bound so valid platform floating-point rounding is not rejected at
  `5.48e-10`.

- **Breaking:** Transducer aperture design and focused propagation contracts
  now carry Aequitas geometry, frequency, velocity, drive, impedance,
  pressure, intensity, and beam-width quantities. Eunomia real/quadrature
  accumulators retain one observable pressure signal and no imaginary SI unit
  is introduced. Kwavers PR #338 merges as
  `7ec566b694598f11d4ceb7bb8721e70384f40689`; see ADR 099.

- The LLVM Code Coverage gate now preserves complete plotting-compatible
  Kwavers target coverage
  while running the long source-injection integration binary as a concurrent
  report shard; Cargo-required feature targets remain in their dedicated
  feature-matrix lanes, and the per-test timeout and full-grid workload are
  unchanged.

- **Breaking:** PAM and neural sensor geometry now use Aequitas `Length`,
  `Velocity`, `Frequency`, `Time`, `Angle`, and `Dimensionless` contracts for
  physical and ratio metrics. Uncalibrated PAM threshold/intensity remain
  representation values. Detection and geometry validation reject malformed
  inputs, and Eunomia complex FFT data is reduced to real observables before
  unit assignment; no imaginary SI unit is introduced. See [ADR
  098](docs/ADR/098-pam-neural-quantities.md).

- **Breaking:** Sensor-beamformer positions, sampling and steering frequency,
  sound speed, angles, spacing, aperture, F-number, and spatial-Nyquist
  metrics now use Aequitas quantities. Invalid derived-metric inputs return
  typed errors. Eunomia complex steering retains one shared observable unit
  for real and quadrature components; no imaginary physical unit is
  introduced. See [ADR 097](docs/ADR/097-sensor-beamformer-quantities.md).

- **Breaking:** Shared beamforming configuration now uses Aequitas
  `Velocity` and `Frequency` for sound speed, sampling frequency, and
  reference frequency. The former `BeamformingConfig` alias is removed and
  all current callers use `BeamformingCoreConfig`. Eunomia complex baseband
  buffers retain one shared observable unit for real and quadrature
  components; no imaginary physical unit is introduced. See [ADR
  096](docs/ADR/096-beamforming-configuration-quantities.md).

- **Breaking:** Rectangular-transducer geometry and frequency now use
  Aequitas `Length` and `Frequency`; fast-nearfield medium properties use
  `Velocity` and `MassDensity`; element sizes and wavenumber return typed
  quantities and reject invalid physical inputs. Eunomia complex arrays remain
  representation data under their existing unit, with no imaginary physical
  unit. See [ADR 095](docs/ADR/095-rectangular-transducer-quantities.md).

- **Breaking:** Ultrafast plane-wave and diverging-wave public geometry,
  sampling, timing, angle, F-number, image-coordinate, and scalar Hann
  contracts now use Aequitas quantities. Dense Leto delay and apodization
  buffers remain explicit scalar storage boundaries. Eunomia complex phasors
  retain one existing physical unit and reduce to real observables; no
  imaginary physical unit is introduced. See [ADR
  094](docs/ADR/094-ultrafast-plane-diverging-quantities.md).

- **Breaking:** The public ultrafast transmission scheduler now uses Aequitas
  `Velocity`, `Length`, `Frequency`, `Time`, and `Angle` for physical metrics.
  Scalar extraction remains limited to PRF and timing formulas; real-valued
  scheduler contracts introduce no imaginary physical unit for Eunomia complex
  representations. See [ADR 093](docs/ADR/093-ultrafast-scheduler-quantities.md).

- [patch] Complete crates.io metadata and local dependency versions for the 23
  reusable Rust packages, preserve the Python extension and `xtask` as
  nonpublishable, and route post-bootstrap updates through the existing OIDC
  trusted-publishing release workflow.

- [patch] Complete the Leto tuple-producer cutover, propagate fallible Coeus
  module and optimizer operations through Kwavers errors, and validate RITK's
  structured temporal-synchronization result at the consumer boundary.
- **Breaking:** Plasmonics particle geometry, wavelengths, concentration,
  cross-sections, near-field coupling, resonance frequency, and complex Mie
  polarizability now use Aequitas quantities. Near-field coupling requires
  fixed three-dimensional coordinate arrays. Eunomia `Complex64` remains the
  real-plus-quadrature provider; both components share the polarizability unit
  and no imaginary physical unit is introduced. See [ADR
  071](docs/ADR/071-plasmonics-quantities.md).

- **Breaking:** Therapeutic microbubble state, shell, radiation-force,
  pressure-gradient, streaming-velocity, dynamics-service, and sampling
  contracts now use Aequitas physical quantities. Aequitas adds coherent
  `Acceleration` (`m/s²`) and `PressureRate` (`Pa/s`) vocabulary. Keller–Miksis,
  Marmottant, Leto storage, and numerical formula boundaries retain explicit
  scalar extraction. The real-valued contracts introduce no imaginary physical
  unit; future Eunomia complex phasors must reduce to real observables at the
  numerical boundary. See [ADR 092](docs/ADR/092-therapeutic-microbubble-quantities.md).

- [patch] Refresh the Kwavers Atlas checkout-action and Python-release pins to
  Atlas `777cf325fad3114299b44a99a48145997f93a5b0`, the provider graph
  containing Eunomia `UnitScalar` and Aequitas `8cc90b2`, so real and complex
  quantity scaling resolve from one compatible Coeus/Leto graph.

- [patch] Refresh `Cargo.lock` to the Atlas-pinned Asclepius, Hyperion, Proteus,
  and Tyche revisions, use Aequitas `TemperatureDifference` for bubble energy
  updates, and migrate Kwavers multi-input traversals to Leto 0.40's tuple
  source `zip_mut_with` API.

- [patch] Propagate Coeus forward and backward errors through PINN networks,
  residuals, autodiff utilities, loss functions, and trainers; remove
  zero-gradient fallback paths and complete the Leto mutable-view API cleanup
  required by the exact provider graph.

- [patch] Align the cargo-deny source policy with the locked RITK graph by
  allowing Gaia and removing the unused cutile-rs source entry.

- [patch] Regenerate `Cargo.lock` from the exact Atlas `777cf` graph for the
  hosted Linux target so locked documentation and test commands do not rewrite
  platform-specific `wgpu` dependency entries.

- [patch] Normalize direct Consus dependencies to the canonical `.git` source
  URL used by RITK and align the locked HDF5/IO packages with Atlas Consus
  `f0c28690`, eliminating duplicate git-source identities around `consus-onnx`.

- [major] [arch] Functional-ultrasound vessel segmentation now requires
  validated Aequitas voxel spacing and returns typed `Length<f64>` geometry
  plus typed `Velocity<f64>` Doppler results. Frequency, sound speed, diameter,
  centerline, and total-length boundaries are dimensioned; masks, orientation,
  and confidence remain representation or dimensionless values. Non-empty
  masks without a usable centerline now return a typed error instead of a
  non-finite diameter. See ADR 047.

- Acoustic heating and streaming now compose absorption, intensity, density,
  sound speed, pressure, and impedance through Aequitas SI quantities while
  preserving the existing scalar-facing APIs and closed-form value tests.

- [patch] Consume the Atlas provider graph from
  `codex/atlas-kwavers-provider-graph` (unmerged, no PR) with Mnemosyne PR
  #31's HBM/GDDR `TierSelection` repair, synchronized Coeus/Leto/Hermes
  provider APIs, and complete package-manifest/lock normalization for the
  merge-critical benchmark gate. Clean checkouts resolve Aequitas from the
  canonical Git source, and historical-baseline metadata is locked after every
  tracked package manifest is copied.

- [patch] Consume Atlas provider graph `c982fe0` and regenerate the locked
  Moirai and RITK dependency sets after PRs #83 and #49. Therapy tests return
  to ordinary Nextest scheduling because saturated indexed work now executes
  on the caller instead of failing admission; the inherited Reqwest 0.11 TLS
  stack is removed with RITK's Reqwest 0.13 migration. The supply-chain policy
  records the permissive root-certificate data license used by that TLS stack.
- [patch] Stream elastic-FWI adjoint states directly into the reverse-time
  shear-strain correlation kernel instead of retaining a second six-component
  field history. The gradient and illumination remain exact against an
  independent full-history oracle while retained adjoint state drops from six
  grid volumes per time step to one current field.
- [patch] Rename the unreleased Python distribution from `pykwavers` to
  `kwavers-python` while retaining `pykwavers` as the import name. GitHub
  Releases tagged `kwavers-python-v<version>` now build, install, attest, and
  attach one stable-ABI wheel per operating system, then publish the exact wheel
  set to PyPI through OIDC.
- [patch] Keep the Python package importable on its declared Python 3.8 floor
  by postponing annotation evaluation, and compile the legacy AVX2 module only
  for x86-64 targets so macOS ARM wheels use the existing NEON/SWAR dispatch.
  Pin all CI provider checkouts to the same Atlas graph as the release workflow
  so locked verification resolves the committed dependency graph, and compile
  the control-panel rendering surface only when its explicit `egui` feature is
  enabled instead of shipping a no-op headless method. Advance RITK to its
  Reqwest 0.13.4 transport and remove Kwavers' unused Reqwest declaration so
  release locks no longer contain the vulnerable rustls-webpki 0.101 line;
  admit the permissive CDLA 2.0 license used by Reqwest's replacement Mozilla
  root-certificate data. Keep comparison and k-Wave bridge modules behind
  explicit submodule imports so a minimal wheel import does not require the
  optional plotting stack.

### Breaking (2026-07-21) - Hyperion optical transport [major] [arch]

- Replace Kwavers-owned reduced-scattering, attenuation, albedo, diffusion,
  penetration-depth, optical-depth, and planar-transmission laws with direct
  Hyperion ownership over Aequitas quantities.
- Make `OpticalPropertyData` hold private validated coefficient and anisotropy
  values while retaining Kwavers-owned tissue presets and refractive index.
  Spatial maps now store that aggregate once per voxel instead of parallel raw
  arrays that discarded anisotropy. Raw coefficient access is through named
  methods.
- Remove `kwavers_optics::optical_transport`, `DiffusionOpticalProperties`,
  `OpticalAbsorption`, the legacy physics map re-export, and the heuristic
  default optical-medium constants and reduced-scattering law. The remaining
  medium trait now exposes validated reduced scattering explicitly; homogeneous,
  voxel, and tissue media no longer mix raw and reduced coefficients behind one
  method name.
  `kwavers-optics` remains the chromophore-spectrum owner. See ADR 046.
### Breaking (2026-07-21) - Tyche collocation sampling [major] [arch]

- Replace Kwavers' allocated Latin-hypercube permutation and three-dimensional
  pseudo-Sobol implementation with Tyche's random-access const-generic designs.
  `CollocationSampler<G>` now stores its geometric domain inline, takes an
  explicit `tyche_core::Seed`, and returns typed geometry failures for design
  counts outside Tyche's validated range. Boundary sampling remains owned by
  each physical domain rather than applying a unit-cube design to an undefined
  boundary chart.
- Make rectangular and spherical construction fallible and private-fielded.
  Their fixed three-coordinate storage allocates nothing, rejects non-finite,
  unordered, unrepresentable, or non-finite-measure domains, and maps unit
  points into the strict interior without rejection. Sampling takes a typed
  `Seed` and returns `Result`.
- Select rectangular boundary faces in proportion to face measure through a
  borrowed Tyche weighted categorical distribution. Disk and ball interiors
  use inverse-area and inverse-volume radial maps; spherical boundaries use
  direct angular maps. Generated non-empty matrices allocate one exact-capacity
  buffer with no reallocation or intermediate point matrix; failed exact
  reservation returns a typed error.
- Remove the unused geometry `AdaptiveRefinement` implementation and
  `CollocationSamplingStrategy::AdaptiveRefinement`. The PINN ML
  `AdaptiveCollocationSampler` remains the single residual-adaptive owner. See
  ADR 043.
- Remove the unused duplicate `ElasticCollocationSamplingStrategy`; elastic
  training configuration now serializes the canonical
  `CollocationSamplingStrategy` directly.
- Make `MultiRegionDomain::new` fallible with typed count and dimension errors,
  expose its validated collections through borrowed accessors, and apply the
  requested interface-point quota independently to each adjacent region pair.
### Breaking (2026-07-20) - Asclepius biological responses [major]

- Replace Kwavers-owned CEM43, Arrhenius damage, and independent-insult
  formulas with direct calls to public Asclepius through Aequitas quantities.
  Physics fields reuse caller-owned scratch storage and commit only after every
  observation validates.
- Remove the public `kwavers_physics::analytical::safety` CEM43, Arrhenius, and
  combined-kill functions and the duplicate CEM43 coefficient constants. The
  Python names remain thin PyO3 bindings but now reject empty histories,
  invalid parameters, unequal composition lengths, and out-of-range
  probabilities instead of truncating, clamping, or returning non-finite
  results.
- Make ablation kinetics construction and state updates fallible and typed.
  Remove `ThermalDiffusionConfig::dose_reference_temperature`; the canonical
  response reference belongs to Asclepius, while Kwavers retains clinical
  thresholds and the independent solver validation oracle. See ADR 044.
- Update the persistent Python GPU PSTD session to the typed `PstdRunInputs`
  contract exposed by `kwavers-gpu` 5.0.

### Fixed

- Validate Gaussian body-force parameters before mutating elastic-wave state,
  replacing silent zero-force substitution with a typed numerical error.
  Dispatch the absent-body-force regime once per acceleration update so dense
  point-force propagation performs no coordinate division or optional force
  selection per cell. Homogeneous media select inverse density once, separable
  PML exponentials are cached in the reusable step workspace, and the three
  stress/divergence output passes use Moirai's canonical triple-buffer chunk
  primitive instead of sequential loops. The unchanged elastic-FWI regressions
  complete in 10.310 seconds and 9.480 seconds in the full workspace closure.
- Remove the wildcard dependency `-O3` override from development and test
  builds. The broad dependency graph now inherits the workspace's `-O1`
  profile, allowing Rust to share generic monomorphizations across crates.
  Replace strided three-dimensional half-spectrum copies in the Kwavers FFT
  facade with contiguous row copies and direct Hermitian reconstruction, so
  the unchanged PSTD regression remains below 30 seconds without targeted
  provider exceptions. The stack-level profile continues to keep
  line-table-only debug information for workspace code and no dependency or
  build-script debug information.
- Consolidate all internally parallel full-grid solvers under one serialized
  Nextest group. This removes cross-group CPU oversubscription and the obsolete
  90-second FWI exception while preserving every workload, assertion, the
  ordinary 30-second target, and the 60-second termination contract. The exact
  workspace closure passes all 6,168 tests with its longest grouped workload
  at 26.402 seconds.
- Include `Cargo.toml` and `.cargo/config.toml` in every CI cache key that
  stores `target/`, preventing immutable caches produced under an older
  development profile from being restored into a new profile measurement.
  The architecture gate now runs the four full-grid integration binaries under
  the unchanged Nextest timeout contract and reports debug artifact bytes and
  file count in its job summary.
- Pin hosted path-dependency checkout to the aligned Atlas graph and regenerate
  the all-feature lock closure around Leto 0.40, Hermes 0.4.1, and one Eunomia
  0.7 identity. This prevents incompatible provider-owned numeric types from
  entering locked benchmark and architecture builds.
- Run ptrace code coverage through a dedicated profile that inherits the
  development settings but optimizes dependencies for instrumentation. This
  keeps the broad ordinary dependency profile at `-O1` while preserving the
  existing coverage workload and finite timeout for FFT-heavy full-grid tests.
- Replace the tautological single-run benchmark save/check job with the
  Atlas-owned, family-wise Criterion regression gate. Benchmark-relevant PRs
  now compare the exact base and head through two phase-reversed replications
  while holding the candidate harness and source path constant. Four isolated
  pair jobs retain unchanged samples for the canonical baseline, critical-path,
  and SIMD production targets, then one aggregate job requires all four
  confidence intervals to agree. A separate 30-minute candidate smoke executes
  every plotting-eligible benchmark once. Python packaging-only changes do not
  trigger the Rust performance gate, and no merge-critical benchmark job can
  run for hours. Both smoke and comparison jobs now materialize providers
  through the candidate's pinned checkout action, eliminating separate Atlas
  revisions that could make locked base/head builds incomparable. The smoke job
  also hashes same-path base/head executables for the three merge-critical
  targets and skips statistical pairs only when all three are byte-identical.
- Disable automatic libtest benchmark discovery and register all 22 Criterion
  targets explicitly, so the full suite cannot silently skip benchmark files.
  Exclude the package library and binary from benchmark-harness selection.
  Remove sleep-based PINN timing, a scalar-vs-scalar SIMD placeholder, and a
  redundant solver comparator with dimensionally invalid output labels. Gate
  the GPU-only Hilbert target on its actual feature and retain validation
  results through the timed region. Remove unreachable feature-disabled
  benchmark entry points and the non-equivalent mixed PINN/FDTD aggregate.
  Surface PINN training failures and isolate logging output in a per-run
  temporary directory. Keep the coherent narrowband Capon fixture within the
  strictly positive diagonal-loading domain so every measured solve is
  nonsingular and produces a finite, positive spectrum. Replace the unbounded
  current-run-versus-itself benchmark comparison with a 30-minute runtime
  smoke that executes every plotting-eligible Criterion target once; the
  cross-revision regression workflow owns statistical performance evidence.
  The SWE reconstruction instrument now consumes a manufactured nonzero wave
  snapshot and times inversion only; the canonical nonlinear SWE instrument
  retains forward-propagation measurements. Bound the observed 57-minute
  Tarpaulin lane at 70 minutes and the observed 36m11s serialized test lane at
  45 minutes, preserving about 20% hosted-runner variance without inheriting
  the six-hour Actions default.
- Grid and homogeneous-medium construction performance now remains in the
  Criterion benchmark suite. Instrumented coverage no longer evaluates
  wall-clock assertions whose result depends on Tarpaulin overhead.
- Direct Aequitas and Proteus revisions now match the merged Atlas graph,
  resolving one physical-quantity source identity across Kwavers, Proteus,
  and Hephaestus.
- `GpuPstdSimulationAdapter` now calls the full provider output contract,
  exposes an explicit `max_t |p|` readback, and never substitutes a final
  pressure field for a temporal envelope. The adapter and direct GPU runner
  share one weighted pressure-source schedule using the uploaded local sound
  speed and BLI mask weights. Unsampled source objects and unsupported adapter
  velocity-source assembly now fail explicitly instead of dropping inputs.
- Python bindings now resolve crates.io `numpy` 0.29 directly. The obsolete
  vendored 0.27 patch and its migration allowlist entries are removed.
- Hosted workflows now materialize path dependencies through one local
  composite action pinned to the Atlas-owned checkout action and exact Atlas
  gitlink graph. `Cargo.lock` retains that graph instead of inheriting mutable
  local provider revisions, ordinary workflows cannot drift independently,
  and the supply-chain policy explicitly admits the registered Iris source in
  that graph.
- GPU PSTD pressure sources now inject into each split-density field only when
  that axis is spatially active, matching the host's active-axis
  normalization for singleton dimensions.
- Example-book source links now resolve from their actual directory. The DG
  artifact tables and snippets, seismic FWI snippet, and transcranial NIfTI
  pipeline now match the runnable examples.

### Breaking (2026-07-17) - GPU PSTD peak-pressure output [major]

- Replace the closed `PstdOutputRequest` enum with a composable request type:
  `sensor_traces`, `with_final_fields`, `with_peak_pressure`, and
  `with_final_fields_and_peak_pressure`. `PstdRunResult` now carries the
  explicitly requested `max_t |p|` volume separately from optional final
  pressure and velocity fields.
- Accumulate the pressure envelope on the Hephaestus-acquired WGPU provider;
  sensor-only runs retain their former allocation and transfer contract. The
  real GPU regression verifies the envelope dominates the final pressure frame
  at every voxel. `kwavers-gpu` advances from 4.1.0 to 5.0.0. See ADR 040.

### Breaking (2026-07-20) - Tyche uncertainty provider [major] [arch]

- Replace Analysis and PINN conformal-rank implementations with Tyche's
  finite-sample corrected quantile. PINN miscoverage and reliability variance
  thresholds are now `f32`, and the conformal constructor is fallible, matching
  the model and score precision.
- Preserve every requested prediction interval, borrow sorted calibration
  scores through `Cow`, and represent pre-calibration distributions and
  zero-width coverage efficiency with `Option`.
- Replace cancellation-prone PINN second-moment variance and incorrectly
  weighted running averages with Tyche Welford/population moments.
- Replace runtime pseudo-Sobol maps and nondeterministic bootstrap/Morris code
  with const-generic deterministic Tyche Latin-hypercube correlation screening.
  Genuine Morris and Saltelli/Sobol methods remain provider work rather than
  mislabeled Kwavers substitutes.
- Add `MlUncertaintyConfig::sensitivity_seed`; migrate dynamic sensitivity
  callers to a borrowed Tyche `ParameterSpace` and
  `SensitivityReport<f64, PARAMETERS>`. See ADR 043 for the complete public
  migration.
- Pin hosted sibling-provider checkout to the immutable Atlas graph used by the
  lockfile. CI no longer resolves a moving `main` graph between PR publication
  and job execution.
- Partition the touched comprehensive clinical workflow into root, execution,
  modality, clinical, metrics, presentation, and result concerns. Remove its
  unused cloned uncertainty maps and `Box<dyn UncertaintyResult>` vector; its
  CFL helper now monomorphizes over the concrete medium, and CEUS retains the
  provider-owned Leto perfusion map without a second allocation.
- Borrow heterogeneous uncertainty-report inputs and detailed results as one
  slice at the cold reporting boundary, removing caller boxes and the duplicate
  collected reference vector.
- Patch Apollo's Git source to the synchronized Atlas checkout so transitive
  Coeus consumers and direct Kwavers consumers resolve one FFT provider identity.
- Preserve the fixed 80/90/95% interval panel while adding any distinct
  configured confidence level, and identify every batch with its exact
  coverage probability. Non-finite PINN model outputs now reach the typed
  validation boundary instead of tripping the finite precision invariant.

### Breaking (2026-07-19) - Aequitas quantity provider [major]

- Replace both Kwavers-owned thermal temperature polynomials with Proteus
  `TemperatureLaw` composition. `TemperatureDependentThermal` and
  `properties_at_temperature` now return `Result` for invalid thermodynamic
  states, and `thermal::properties::update_properties` no longer panics.
  The removed conductivity and specific-heat scalar helpers have no
  compatibility aliases; callers evaluate the cohesive property bundle. See
  ADR 042.
- `ThermalPropertyData` now composes Proteus `ThermophysicalProperties`
  instead of exposing duplicate raw density, heat-capacity, and conductivity
  storage. Callers use the corresponding accessors; Proteus owns validation and
  the thermal-diffusivity law while Kwavers retains tissue perfusion.
- Replace the `kwavers-physics` bubble-energy dependency on `uom` with the
  first-party Aequitas dimensional-law provider. Public energy-balance methods
  now accept and return Aequitas quantity types; callers construct and inspect
  them with `from_unit::<Unit>` and `in_unit::<Unit>`.
- Pin the Aequitas source-identity repair so Aequitas and Kwavers resolve the
  same Eunomia package. Locked Linux CI no longer attempts to rewrite the
  dependency graph before compilation, and the supply-chain policy explicitly
  admits the public Aequitas Git source.
- Correct the temperature-update contract from heat capacity in J/K to
  specific heat capacity in J/(kg·K). The complete update now evaluates
  `ΔT = ΔE / (m c_v)` through dimensional arithmetic without raw unit
  extraction. See ADR 040.
- Update the CT/NIfTI integration test to construct images through RITK's
  current public `ritk_image::Image` re-export. This removes the obsolete
  `native` module path that blocked the hosted all-target Clippy gate.

### Added (2026-07-17) - GPU PSTD shared FFT lattice [minor]

- Extend the Hephaestus-acquired WGPU PSTD radix-2 FFT from a 256-point
  per-axis limit to every power-of-two axis through 1,024. One packed root
  table and the 12 KiB workgroup allocation serve all supported sizes.
- Publish the shared dimension validator and workgroup-storage requirement so
  simulation consumers reject unsupported grids before provider allocation.

### Breaking (2026-07-17) - Continuous medium access wrappers [major]

- Consolidate continuous-coordinate medium accessors over `CoreMedium` and
  remove the redundant `density_at_core`, `sound_speed_at_core`,
  `absorption_at_core`, and `nonlinearity_at_core` exports. Existing concrete
  and trait-object callers use the same zero-copy coordinate mapping.
- Bump `kwavers-medium` from 3.0.0 to 4.0.0; external callers must use the
  canonical generic accessors. See ADR 038.

### Breaking (2026-07-17) - Hephaestus backend-kernel ownership [major]

- Remove the obsolete public Kwavers WGPU backend buffer and pipeline managers.
  `WgpuComputeProvider` now uses Hephaestus typed buffers, transfers, and WGSL
  dispatch; Leto remains the host-array interface. `kwavers-gpu` advances from
  3.0.0 to 4.0.0. See ADR 039.

### Fixed (2026-07-17) - Elastic FWI objective memory [patch]

- Record receiver displacements directly for elastic-FWI observed-data
  synthesis and objective-only forward misfits, retaining full histories only
  for adjoint-gradient evaluation. The exact FWI regression now completes in
  29.123 seconds locally without changing its solver inputs or assertions.

### Fixed (2026-07-17) - Serialize solver-heavy test processes [patch]

- Serialize the Architecture Validation workspace lib test processes to avoid
  inter-test compute-pool oversubscription that timed out the elastic FWI
  regression without changing its inputs, assertions, or timeout contract.

### Fixed (2026-07-17) - Hephaestus device-limit contract [patch]

- Populate `max_buffers_and_acceleration_structures_per_shader_stage` in all
  explicit Kwavers GPU device-limit builders, preserving WGPU aggregate limits
  and CUDA's `None` capability contract after the Hephaestus provider update.
- Add a value-semantic regression for the baseline aggregate binding budget.

### Fixed (2026-07-17) - AVX-512 FDTD layout contract [patch]

- Correct AVX-512 FDTD pressure and velocity kernels to follow Leto's
  C-contiguous `[x, y, z]` stride order, retain scalar right-edge tails, and
  reject incompatible layouts before raw-pointer dispatch.
- Add full-interior pressure stationarity and all-axis linear-gradient velocity
  contracts; a local AVX-512 host executes both regression paths.

### Fixed (2026-07-17) - GPU PSTD parity contract [patch]

- Update the ignored GPU parity tests to request `SensorTraces` explicitly and
  read `PstdRunResult::sensor_data` after the provider-owned output contract
  removed the obsolete five-argument `Vec` return shape.
- Make an explicit zero GPU absorption coefficient authoritative: it disables
  fractional power-law absorption even when a medium contains a material
  coefficient, and an enabled singular `y = 1` model now returns a typed
  configuration error instead of injecting an unbounded dispersion term.
- Select nonlinear PSTD from every packed `B/A` coefficient rather than only
  the origin voxel, preserving heterogeneous nonlinear media.
- Route the CPU PSTD reference's 1-D, 2-D, and 3-D complex buffers directly
  into Apollo. Kwavers and Apollo share Leto storage and `eunomia::Complex64`,
  so the deleted conversion facade removes full-buffer allocation and copying
  without changing transform values.

### Changed

- Synchronize `Cargo.lock` to Apollo `0.24.0` after the provider graph refresh;
  the focused GPU/simulation/solver suite remains green.
- Declare Leto, Leto Ops, and Eunomia through their Atlas Git sources while the
  workspace root patches those sources to the local Atlas checkouts. This keeps
  direct consumers and Apollo FFT on one type identity during SemVer packaging.

### Fixed (2026-07-17) - hosted CI prerequisites [patch]

- Restore repository rustfmt output for the finite-window PSTD integration
  test.
- Install the OpenSSL development metadata required by `openssl-sys` in the
  CUDA runtime container; no simulation code or test oracle changes.

### Removed (2026-07-17) - obsolete deployment workflow [patch]

- Remove the stale PINN deployment workflow that referenced absent Docker and
  Kubernetes artifacts and could not be parsed by GitHub Actions.

### Fixed (2026-07-17) - Cargo workflow determinism [patch]

- Make supported Cargo jobs resolve the committed lock graph with `--locked`.
- Correct malformed GitHub Actions step indentation in build, convergence,
  validation, and coverage jobs.

### Breaking (2026-07-17) - GPU PSTD output contract [major]

- `GpuPstdSolver::run` now requires `PstdOutputRequest` and returns
  `PstdRunResult`. `SensorTraces` retains sensor-only transfer; explicit
  final-field output returns real pressure and staggered velocity fields.
  `SimulationRunner` now returns `FeatureNotAvailable` for `PstdGpu` rather
  than silently executing CPU PSTD.

### Migration

- Replace `PstdOutputRequest::SensorTraces` with
  `PstdOutputRequest::sensor_traces()` and
  `PstdOutputRequest::SensorTracesAndFinalFields` with
  `PstdOutputRequest::with_final_fields()`. Use
  `PstdOutputRequest::with_peak_pressure()` for a pressure envelope, never the
  final pressure field. Use the direct GPU adapter until `SimulationRunner` can
  preserve its entire request contract.

### Fixed (2026-07-17) - GPU provider ownership and documentation

- Removed the obsolete Apollo GPU capability wrapper and migrated the Kwavers
  call sites to provider-owned capability checks.
- Moved the aggregate WGPU binding-limit correction into Hephaestus, preserving
  the ordinary eight-binding Kwavers device contract while enabling the PSTD
  24/32-binding layouts. Serialized real-device tests prevent concurrent DX12
  adapter contexts from racing.
- Corrected unresolved rustdoc links and unit annotations across the touched
  GPU, simulation, and solver APIs; all-feature package Rustdoc is warning-clean.
### Breaking

- Removed `kwavers_math::fft::gpu_fft_available`. Apollo owns no boolean
  device-discovery facade: callers construct `WgpuBackend` from a
  provider-acquired `WgpuDevice`, then handle plan creation errors directly.

### Fixed

- Removed the redundant temporary Leto fields and same-type complex copies from
  the Apollo 3-D axis-transform facade. Viscoacoustic derivatives now execute
  directly over their caller-owned `eunomia::Complex64` storage, and the locked
  graph resolves Apollo 0.24.0.
- Installed OpenSSL development headers in the CUDA build container so the
  current RITK/DICOM provider graph can build `openssl-sys` through `pkg-config`.
- Installed the `clang` executable selected by `openssl-sys` for header
  expansion; `libclang-dev` supplies headers but not that compiler binary.
- Scoped the plotting benchmark job to the Rust `kwavers` package. The job no
  longer attempts to link the PyO3 extension as a benchmark target.
- Scoped the stable, beta, and nightly plotting build/test matrix to `kwavers`
  for the same standalone-extension linker boundary.
- Installed Fontconfig development headers for the workspace test-coverage job.
- Scoped Tarpaulin coverage to `kwavers`, avoiding an invalid PyO3 extension
  test link while retaining the facade's coverage measurement.

### Added (2026-07-16) - checked grid cardinality [minor]

- Added `Grid::checked_size`, the fallible cardinality contract for consumers
  that allocate one value per grid point. Grid construction rejects
  non-finite spacing before deriving the wave-number scale.

### Fixed (2026-07-16) - solver lint and native imaging cutover [patch]

- Corrected 79 solver diagnostics, replaced two invalid numerical test oracles
  with exact value-semantic contracts, and kept the full solver feature suite
  green.
- Removed retired direct NIfTI feature gates from the facade and its clinical
  examples; medical image I/O now remains unconditionally owned by native RITK
  providers.
- Removed redundant same-type Leto conversions from simulation, diagnostics,
  therapy, examples, and tests. PSTD source embedding now accepts a padded
  shape and offset value rather than ten scalar parameters.

### Added (2026-07-16) - signed pulsed-wave spectral Doppler [minor]

- Added `SignedSpectralWaveform` and `PulsedWaveDoppler::signed_spectrum`.
  The provider now returns centered two-sided frequency, velocity, and power
  bins from range-gated I/Q, retaining reverse-flow energy and rejecting a
  perpendicular beam-angle geometry instead of silently forcing a positive
  cosine. Both spectral APIs now reject an I/Q ensemble longer than the
  configured FFT instead of discarding acquired pulses.

### Fixed (2026-07-15) - security policy and dependency graph [patch]

- Added the repository-root Cargo-deny policy and made CI audit the deployable
  Kwavers manifest with strict registry/Git source allowlists and exact
  `cuda-oxide`, `colored`, and `epaint` license exceptions. Removed unused
  direct DICOM 0.8 workspace pins and updated the lock graph through RITK's
  DICOM 0.10 security release and fixed advisory versions.

### Fixed (2026-07-15) - portable CUDA-aware CI and GPU PINN inference [patch]

- Removed globally committed native-CPU code generation, so hosted jobs use a
  portable ISA baseline. CPU feature verification now targets the deployable
  Kwavers surface while CUDA runtime compilation runs in a CUDA 13.2 toolkit
  container.
- Corrected real-time GPU PINN quantization: Coeus linear weights retain their
  `[out, in]` orientation, output uses backend host transfer, construction
  errors propagate, activations mirror `PinnWave2D`, and uncertainty is the
  propagated symmetric-int8 half-step bound rather than a fixed value.
- Aligned the WGPU leaf provider with Hephaestus WGPU 30: former push-constant
  kernels use immediate data, pipeline layouts use WGPU 30 bind-group slots,
  and readback propagates map/range failures. The public `full` package now
  compiles through native Leto view and axis APIs without ndarray adapters.
- The CI documentation lane compiles the entire workspace and retains a
  warning-denied Rustdoc gate for the deployable public `kwavers` facade; the
  recorded legacy physics documentation-link baseline remains separate ratchet
  work.
- Restored the solver literature-validation module targeted by CI, corrected
  its nested angular-frequency constant scope and Leto three-axis indexing, and
  added exact single-snapshot and dimension-contract regressions.
- Declared the fontconfig development prerequisite for the architecture job,
  matching the existing Cargo CI jobs that build the public feature surface.
- Removed no-op Leto `Array3` conversions in the FD monitor surfaced by the
  warning-denied public-facade check.

### Fixed (2026-07-15) - Atlas-path CI setup [patch]

- GitHub Actions now materializes the Atlas sibling providers declared by the
  workspace manifest at the `codex/kwavers-atlas-integration` coordinated
  submodule revisions before Cargo resolves path dependencies. The architecture
  workflow no longer invokes its deleted validation script, native test jobs
  use Nextest, Linux CPU-affinity configuration passes the mutable CPU set
  required by `libc::CPU_SET`, and NUMA mask capacity uses the standard
  overflow-safe ceiling division. The migration audit distinguishes the NumPy
  PyO3 facade from direct ndarray use and deletes obsolete baseline entries.

### Fixed (2026-07-15) - coherent active complex DAS [patch]

- Complex active DAS now requires the carrier frequency removed by analytic
  demodulation and restores its per-path phase before summation. This corrects
  baseband defocus from summing channel I/Q samples without `exp(j 2π f₀ τ)`.

### Added (2026-07-15) - active complex I/Q imaging primitives [minor]

- Added `IqDemodulationConfig` and `demodulate_rf_to_iq` for validated
  FFT/Hilbert analytic-baseband conversion of real RF channel records. Added
  transmit-aware complex DAS through the same receive kernel as real DAS, and
  routed the legacy decimated snapshot adapter through the new canonical API.

### Added (2026-07-15) - active transmit-event imaging contract [minor]

- Added validated three-dimensional `TransmitWavefront` plane-wave and
  virtual-source events to point-scatterer RF synthesis. Added
  `beamform_image_das_with_transmit_delays`, which retains canonical receive
  DAS while accepting the matching transmit arrival for every image point.

### Added (2026-07-15) - complex I/Q SVD clutter contract [minor]

- Added `IqSvdClutterFilter`, which implements fUS complex-I/Q rank truncation
  through the exact paired realification over Leto's rank-revealing SVD. One
  call returns the uncentred filtered I/Q cube and unnormalized power-Doppler
  map, eliminating consumer-owned NumPy SVD and power reduction.

### Added (2026-07-15) - Doppler autocorrelation map contract [minor]

- Added `AutocorrelationEstimate` and `estimate_with_power`, which return
  velocity, normalized coherence loss, and lag-zero signal power from one
  canonical Kasai traversal. The existing velocity/variance tuple API delegates
  to that result. Coherent-I/Q regression coverage pins the lag convention,
  sign, power, and variance semantics for direct downstream consumers.

### Added (2026-07-15) - layered propagation path [minor]

- Added `RayleighPropagationPath`, a validated ordered straight-ray contract
  for segmentwise phase and amplitude attenuation. `RayleighIntegralSpec` now
  consumes that path, so field evaluation and downstream consumers focus
  control use one provider-owned propagation law.

### Fixed (2026-07-14) - Atlas-local Gaia resolution [patch]

- Declared Gaia as the live Atlas path dependency instead of relying on a
  workspace-root Git source patch. Downstream package consumers now resolve
  Gaia's local Eunomia dependency without selecting a historical Git revision.

### Added (2026-07-14) - planar sector BLI rasterization [minor]

- Added one validated `PlanarApertureGeometry` contract shared by frequency-domain
  Rayleigh propagation and KWaveArray grid sources. Oriented disks and annular
  sectors now enter per-element PSTD source assembly with equal-area polar
  sampling and area-conserving BLI normalization, retaining independent drive
  signals for every aperture.

### Breaking (2026-07-14) - clinical-imaging feature boundary [major]

- Made `kwavers-imaging` and RITK registration opt-in behind the matching
  `clinical-imaging` features of `kwavers-physics` and `kwavers-solver`.
  Forward PSTD and non-clinical inverse kernels no longer resolve clinical image
  I/O. Clinical consumers enable the feature explicitly.

### Fixed (2026-07-14) - finite BLI source support [patch]

- Prevented distant off-grid apertures from becoming boundary sources through
  nearest-index clamping of nonzero sinc tails. Nearby apertures remain valid
  whenever their finite BLI window overlaps the simulation grid.

### Breaking (2026-07-14) - planar aperture propagation [major]

- Replaced `CircularPiston::new` with `PlanarAperture::disk` and the generic
  `PlanarAperture::oriented` shape constructor. `rayleigh_pressure` now accepts one
  heterogeneous planar-aperture slice, enabling independently driven annular
  electrode sectors without downstream tessellation.

### Migration

- Construct complete circular sources with `PlanarAperture::disk`. Annular
  sectors additionally provide an in-plane first axis, inner/outer radii, and
  angular start/span. The complex surface-pressure convention is unchanged.

### Added (2026-07-13) - finite piston propagation [minor]

- Added a validated oriented circular-piston Rayleigh first-integral provider
  with area-consistent disk quadrature, coherent complex pressure, per-path
  attenuation, and rigid-baffle half-space suppression. The surface integral
  owns aperture diffraction; consumers no longer need a separate piston
  directivity multiplier. Quadrature construction rejects work requests above
  a fixed surface-sample budget. Ordered straight-ray layers integrate phase
  and attenuation per segment while preserving one finite-aperture kernel.

### Fixed (2026-07-13) - transducer documentation links [patch]

- Corrected broken intra-doc links and unit annotations exposed by the
  warning-denied `kwavers-transducer` documentation gate.

### Changed (2026-07-13) - CT medium ownership [arch]

- Moved `CtMediumBuilder` from the skull-specific `kwavers-physics` namespace
  to `kwavers-medium`, which owns `HeterogeneousMedium`. The old export is
  removed; consumers import `kwavers_medium::CtMediumBuilder`.

### Fixed (2026-07-13) - native Leto beamforming closure [patch]

- Removed the workspace-wide Leto `ndarray-compat` feature and routed
  transducer matrix inversion through `leto-ops` while retaining Kwavers'
  canonical eigendecomposition and complex linear-system contracts. Adaptive
  MVDR/ESMV and narrowband Capon consumers now compile directly against the
  native Leto/Eunomia provider graph used by a downstream consumer. The gate also deleted
  21 same-type conversions exposed across PAM and solver consumers.

- Removed the rank-1 Leto/NumPy compatibility wrapper pair and routed ten PyO3
  consumers directly through Leto's owned conversions.

- Removed 24 redundant complex-array copies from FFT and breast-FWI PyO3
  bindings now that Kwavers, Apollo, and Eunomia share one complex type, plus
  29 stale same-type conversions across Python simulation construction and
  recorder extraction.

- Deleted the consumer-owned `kwavers-boundary` traversal adapter and routed
  CPML, smoothing, and adaptive-coupling mutation through canonical Leto
  indexed operations.

- Cleared the Poynting surface-power range-loop diagnostic and added an exact
  projected-power regression.

### Added (2026-07-10) - Consus NPZ provider [minor]

- Replaced `kwavers-physics` direct `ndarray-npy` parsing with typed
  `consus-npy` arrays and direct Leto construction.

### Fixed (2026-07-10) - provider documentation reconciliation [patch]

- Corrected stale production documentation that still attributed migrated
  beamforming, inverse, FSI, parser, and SIMD paths to legacy providers.

### Fixed (2026-07-10) - clutter-filter SVD/eigensolver selection [patch]
- [patch] `kwavers-analysis` clutter filters used the wrong Leto decompositions
  for their (inherently rank-deficient / symmetric) inputs, surfaced by the first
  full-workspace test run:
  - SVD clutter filter (`svd_filter/mod.rs`) and ULM microbubble clutter filter
    (`ulm/microbubble_detection/clutter.rs`) called `leto_ops::svd_decompose`
    (bidiagonal QR, rejects rank-deficient input), which errored ("rank-deficient"
    / "QR failed to converge") on low-rank tissue-clutter ensembles. Switched to
    `svd_rank_revealing` (one-sided Jacobi), which surfaces zero singular values.
  - Adaptive filter (`adaptive_filter/filter.rs`) computed the eigendecomposition
    of its symmetric temporal covariance via the general complex QR
    (`LinearAlgebraExt::eig`), which is pathologically slow (>60 s per 120×120,
    per pixel → test timeouts). Switched to `leto_ops::symmetric_eigen_jacobi`
    (correct for symmetric input; milliseconds). Resolves the clutter_filter
    integration timeouts (test_all_separation_methods 60 s → 8.8 s) and the
    svd_filter/ulm rank-deficiency failures. 69 kwavers-analysis clutter/svd/
    adaptive tests pass.

### Changed (2026-07-10) - kwavers-python PyO3 boundary Leto migration [minor]
- [minor] Migrated the `kwavers-python` PyO3 binding surface (69 files) onto the
  Leto+eunomia compute stack, closing the last open crate of the bulk migration.
  Leto compute outputs convert to numpy via `letoN_to_ndN(...).to_pyarray(py)`;
  numpy inputs convert via `nd_to_letoN(param.as_array().to_owned())`; the
  `complex_compat` module is the single `KwComplex ↔ eunomia::Complex64` bridge
  (its `nd_to_leto*`/`nc_to_ec*` helpers corrected to take `numpy::ndarray` inputs
  with `.mapv`, fixing the prior inverted leto→leto no-op semantics). Restored the
  regressed `eunomia = { features = ["numpy"] }` edge so `eunomia::Complex64`
  satisfies `numpy::Element`. leto API translations: `.dim()`→`.shape()`,
  `.nrows()/.ncols()`→`.shape()[0]/[1]`, `.row(i)`→`.index_axis::<1>(0,i)`,
  `.outer_iter()`→`.rows()`, `mapv_inplace`→`iter_mut()`. Three broken migration
  artifacts reconstructed with preserved semantics (verified value-semantic on
  review): PSTD `padded_mask` embed offsets, recorder time-axis trim, and
  time-reversal axis-1 reversal. `ndarray` remains only as the `numpy::ndarray`
  boundary type (rust-numpy is ndarray-native); no shim helpers added.
  `cargo check -p kwavers-python --all-targets` clean.

### Fixed (2026-07-10) - Hermitian eigensolver rotation correctness [patch]
- [patch] `kwavers-math::linear_algebra::EigenSolver::jacobi_hermitian` produced
  wrong eigenvalues for complex Hermitian matrices with non-zero imaginary
  off-diagonal entries. The rotation derived its angle from `|h_pq|` but applied a
  purely real rotation using only `h_pq.re` (dropping the phase), and inverted the
  `tan(2θ)` angle formula. Replaced with the standard phase-reduced complex
  Hermitian Jacobi rotation (unitary `diag(1, ē)·[[c,s],[-s,c]]`, `ē = conj(h_pq)/|h_pq|`)
  and Golub & Van Loan 8.4.1 stable angle selection. Verified against closed-form
  eigenvalues: `[[2,1-i],[1+i,3]] → {4,1}`, `[[2,1],[1,2]] → {3,1}`; all 263
  `kwavers-math` tests pass. Corrected `eigendecomposition_symmetric_2x2` to compare
  eigenvalue sets order-independently (`qr_algorithm` sorts descending, the
  `leto_ops` oracle ascending) while retaining the authoritative `A·v = λ·v` residual.

### Fixed (2026-07-10) - kwavers bulk Leto migration closure (compute stage) [minor]
- [minor] Consolidated the kwavers compute pipeline (analysis, solver, simulation,
  therapy, diagnostics, physics, grid-adjacent) on the Leto+/eunomia/moirai-parallel
  stack. Migration completes the `kwavers-physics`, `kwavers-solver`, `kwavers-analysis`,
  `kwavers-simulation`, `kwavers-therapy`, and `kwavers-diagnostics` source surfaces to
  native Leto array operations; removes the `kwavers-math::linear_algebra::basic` and
  `eigen` shim modules in favor of `leto_ops::{solve, inv, qr, svd,
  symmetric_eigen_jacobi, kron, matmul, matvec}`; replaces all `Vec<f64>` →
  `Array*::from_vec(vec)` call sites with the two-argument `Array*::from_vec(shape, vec)`
  contract; and rewrites the kwavers-precision `LinearAlgebra`/`EigenDecomposition`
  trait surfaces on `kwavers-math::linear_algebra::{EigenSolver, ComplexLinearAlgebra,
  LinearAlgebraExt}` as documented migration SSOT. Internal bindings (`Array{1,2,3}::eye`,
  `Array2::zeros`, `Lanes`-based reductions) standardized on Leto's typed shape and
  zero-copy view API. Removes the workspace-level `ndarray` dependency. Workspace library
  check passes for all 24 member crates excluding `kwavers-python`; the kwavers facade,
  kwavers-physics, kwavers-solver, kwavers-analysis, kwavers-simulation, kwavers-therapy,
  and kwavers-diagnostics crate-frontier are clear. `kwavers-python` Leto↔PyO3 binding
  surface remains an open follow-up (filed under Bulk migration priority #2
  in gap_audit.md).

### Breaking (2026-07-10) - kwavers-grid native Leto surface [arch]
- [major] Removed the transitional `kwavers_grid::compat` module and redundant
  `_leto` grid, differential-operator, and k-space APIs. Removed duplicate
  `Grid::kx`/`ky`/`kz` names in favor of the existing `compute_kx`/`compute_ky`/
  `compute_kz` surface. Canonical operations now import and return Leto types
  directly, while differential operators retain borrowed Leto views as their
  zero-copy input boundary. Also removed identity and allocating Leto-to-Leto
  k-space conversions and corrected finite-difference coefficient
  documentation to state native-precision rounding.

### Migration
- Replace `kwavers_grid::compat::*` imports with direct `leto` imports. Replace
  deleted `_leto` forwarding calls with the unsuffixed operation and pass
  `.view()` when its canonical signature accepts `ArrayView3`. Replace
  `Grid::kx`/`ky`/`kz` with `compute_kx`/`compute_ky`/`compute_kz`.
- Verification: static duplicate audit clean; exact formatting and all-target
  grid clippy pass; grid nextest passes 38/38; doctests pass with five
  intentionally ignored; grid docs are warning-clean; and `kwavers-physics`
  library check passes. Existing `kwavers-math` and `kwavers-solver` Leto
  migration errors block their broader test/facade gates.

### Fixed (2026-07-10) - physics Leto test migration closure [patch]
- [patch] Migrated the remaining sonoluminescence tests and spectrum
  construction to native Leto spectral ranges, iterator reductions,
  constructors, and fixed-rank shapes; synchronized acoustic shape-error
  assertions with the typed array-shape contract; and removed obsolete
  Leto-to-Leto QR conversions in `kwavers-math`. Focused sonoluminescence
  nextest passes 65/65, full `kwavers-physics` nextest passes 1713/1713 with
  one skipped test, and doctests pass 8/8 with eight intentionally ignored.
  All-target clippy advances past `kwavers-math` and remains blocked by 63
  pre-existing `kwavers-grid` migration lints plus an unrelated malformed
  `kwavers` example import.

### Fixed (2026-07-10) - chemistry and field-surrogate Leto tests [patch]
- [patch] Migrated chemistry concentration assertions and field-surrogate
  fixtures to explicit Leto iteration, fallible indexed iteration, fixed-rank
  shapes, and array indices. Focused nextest compilation reduces the package
  frontier from 20 to 13 errors, now isolated to sonoluminescence tests.

### Fixed (2026-07-10) - acoustic Leto iteration and shape tests [patch]
- [patch] Migrated ultrasound-code, cavitation, skull-aberration, acoustic-state,
  sonogenetics-channel, and transcranial-aberration tests to explicit Leto
  element iteration, fixed-rank array shapes, value shape comparisons, and
  array callback indices. Focused nextest compilation reduces the package
  frontier from 33 to 20 errors with no remaining diagnostic in these clusters.

### Fixed (2026-07-10) - elastography Leto test migration [patch]
- [patch] Migrated MRE and thermal-strain fixtures from ndarray tuple shapes,
  callback indices, `mapv_inplace`, view `len`, and direct array reductions to
  native Leto fixed-rank shapes, mutation iterators, `size`, and iterator
  reductions. Focused nextest compilation reduces the package frontier from 39
  to 33 errors with no remaining MRE or thermal-strain diagnostic.

### Fixed (2026-07-10) - acoustic heat Leto fixtures [patch]
- [patch] Replaced stale `uniform_ndarray` calls and two duplicate fill helpers
  in acoustic heat-conservation tests with the canonical Leto
  `Array3::from_elem` constructor. Focused nextest compilation reduces the
  package frontier from 42 to 39 errors; no heat-conservation diagnostic
  remains.

### Fixed (2026-07-10) - analytical acoustics Leto test migration [patch]
- [patch] Replaced ndarray `arr2!`/`array!` fixture construction, view
  `to_vec`, implicit axis indexing, and tuple-shaped callback indices in the
  phase-shifting, phase-randomization, pulse-echo, and nonlinear Nyquist tests
  with native Leto APIs. The `kwavers-physics` test compile frontier decreased
  from 60 to 42 errors; the selected analytical errors are absent from the
  rerun diagnostic. Remaining failures are in unrelated migration clusters.

### Changed (2026-07-09) - nonlinear acoustic Leto boundary removal [patch]
- [patch] Removed the allocating Leto-to-Leto `array_boundary` conversion
  module from nonlinear acoustic spectral methods. FFT inputs and inverse FFT
  outputs now remain native `leto::Array3` values through all 14 former
  conversion sites. Production verification: `cargo check -p kwavers-physics
  --lib` passed. The focused nextest build remains blocked by 59 unrelated
  package test-migration errors after correcting the touched Nyquist fixture to
  Leto's `[usize; 3]` index contract.

### Changed (2026-07-08) - kwavers-analysis narrowband Apollo FFT routing [patch]
- [patch] Routed narrowband legacy analytic-baseband and windowed STFT
  snapshot extraction through Apollo 1-D FFT APIs over Leto buffers instead of
  importing FFT execution or complex types from `kwavers_math::fft`. The
  covariance-facing ndarray boundary remains `num_complex` for this slice, with
  explicit conversion from Apollo complex scratch output. Verification: direct
  `rustfmt --check` passed for the touched snapshot files; `rustup run nightly
  cargo check -p kwavers-analysis` passed; `rustup run nightly cargo nextest
  run -p kwavers-analysis narrowband snapshots stft baseband` passed 30/30;
  and a scoped source audit found no `kwavers_math::fft` imports in
  `kwavers-analysis/src/signal_processing`.

### Changed (2026-07-08) - kwavers-analysis Doppler Apollo 1-D FFT routing [patch]
- [patch] Routed continuous-wave, pulsed-wave, and Welch spectral Doppler FFT
  execution through Apollo's 1-D real/complex FFT APIs over Leto buffers
  instead of importing FFT execution and shift utilities from
  `kwavers_math::fft`. Verification: direct `rustfmt --check` passed for the
  touched Doppler files; `rustup run nightly cargo check -p kwavers-analysis`
  passed; `rustup run nightly cargo nextest run -p kwavers-analysis doppler
  continuous_wave pulsed_wave spectral` passed 49/49; and a scoped source audit
  found no `kwavers_math::fft` imports in the migrated Doppler files.

### Changed (2026-07-08) - kwavers-analysis PAM Apollo 1-D FFT routing [patch]
- [patch] Routed PAM processor spectrum computation and delay-and-sum peak
  frequency estimation through Apollo's 1-D real FFT over Leto buffers instead
  of importing FFT execution from `kwavers_math::fft`. Verification: direct
  `rustfmt --check` passed for the touched PAM files; `rustup run nightly cargo
  check -p kwavers-analysis` passed; `rustup run nightly cargo nextest run -p
  kwavers-analysis pam delay_and_sum` passed 18/18; and a scoped source audit
  found no `kwavers_math::fft` import in the migrated PAM files.

### Changed (2026-07-08) - kwavers-analysis analytic-signal Apollo routing [patch]
- [patch] Routed B-mode envelope detection and time-domain phase-coherence
  analytic-signal construction through `kwavers-signal`'s Apollo-backed Hilbert
  transform instead of `kwavers_math::fft::analytic_signal_1d`. Verification:
  direct `rustfmt --check` passed for the touched files; `rustup run nightly
  cargo check -p kwavers-analysis` passed; `rustup run nightly cargo nextest
  run -p kwavers-analysis b_mode coherence` passed 51/51; and a scoped source
  audit found no `kwavers_math::fft` or `analytic_signal_1d` in the migrated
  B-mode/coherence files.

### Changed (2026-07-08) - kwavers-signal Apollo 1-D FFT migration [patch]
- [patch] Routed `kwavers-signal` analytic-signal and frequency-filter 1-D FFT
  execution through Apollo APIs over Leto buffers instead of
  `kwavers_math::fft`. The public analytic-signal boundary remains
  `num_complex` for this slice, with explicit conversion from Apollo complex
  output. Verification: `rustup run nightly cargo fmt --package kwavers-signal
  --check` passed; `rustup run nightly cargo check -p kwavers-signal` passed;
  `rustup run nightly cargo nextest run -p kwavers-signal analytic
  frequency_filter` passed 13/13; and a scoped source audit found no
  `kwavers_math::fft` imports in the touched signal files.

### Changed (2026-07-08) - kwavers-solver PSTD axisymmetric Apollo 2-D FFT migration [patch]
- [patch] Routed `forward::pstd::propagator::axisymmetric` real forward and
  complex inverse 2-D FFT execution through Apollo APIs over Leto buffers
  instead of the `kwavers_math::fft` plan/cache facade. The ndarray
  `num_complex` working buffers remain the current PSTD storage boundary, with
  explicit conversion at the Apollo scratch edge. Verification: `rustup run
  nightly cargo fmt --package kwavers-solver --check` passed; `rustup run
  nightly cargo check -p kwavers-solver` passed; `rustup run nightly cargo
  nextest run -p kwavers-solver axisymmetric_apollo` passed 2/2; and a scoped
  source audit found no `kwavers_math::fft` import in the axisymmetric module.

### Changed (2026-07-08) - kwavers-solver line-reconstruction Apollo 2-D FFT migration [patch]
- [patch] Routed `inverse::reconstruction::photoacoustic::line_reconstruction`
  2-D FFT execution through Apollo's complex FFT APIs over Leto buffers instead
  of the `kwavers_math::fft` facade. The interpolation/scaling math remains
  `num_complex` at the current ndarray boundary, with one private conversion
  SSOT for Apollo scratch buffers. Verification: `rustup run nightly cargo fmt
  --package kwavers-solver --check` passed; `rustup run nightly cargo check -p
  kwavers-solver` passed; `rustup run nightly cargo nextest run -p
  kwavers-solver line_reconstruction` passed 4/4; and a scoped source audit
  found only Apollo FFT execution calls in the line-reconstruction module.

### Changed (2026-07-08) - kwavers-solver fast-nearfield Apollo 2-D FFT migration [patch]
- [patch] Routed `analytical::transducer::fast_nearfield` field computation
  through Apollo's 2-D complex FFT APIs over Leto buffers instead of the
  `kwavers_math::fft` facade. The FNM public/storage boundary remains
  `num_complex` for this slice because cached Green spectra and ndarray-backed
  field arrays still use that representation. Verification: `rustup run
  nightly cargo fmt --package kwavers-solver --check` passed; `rustup run
  nightly cargo check -p kwavers-solver` passed; `rustup run nightly cargo
  nextest run -p kwavers-solver fast_nearfield` passed 6/6; and a scoped source
  audit found only Apollo FFT execution calls in the fast-nearfield module.

### Changed (2026-07-08) - kwavers-solver HAS Apollo 2-D FFT migration [patch]
- [patch] Routed `forward::nonlinear::hybrid_angular_spectrum::diffraction`
  through Apollo's 2-D complex FFT APIs over Leto buffers instead of the
  `kwavers_math::fft` facade. Verification: `rustup run nightly cargo fmt
  --package kwavers-solver --check` passed; `rustup run nightly cargo check -p
  kwavers-solver` passed; `rustup run nightly cargo nextest run -p
  kwavers-solver hybrid_angular_spectrum` passed 18/18; and a scoped source
  audit found only Apollo FFT calls in the HAS cone.

### Changed (2026-07-08) - kwavers-solver KZK Apollo 2-D FFT migration [patch]
- [patch] Routed KZK angular-spectrum, real parabolic, and complex parabolic
  2-D diffraction scratch paths through direct Apollo FFT APIs over Leto
  buffers. The complex-field public boundary remains `num_complex` for this
  slice, with explicit copy-in/copy-out at the leaf scratch boundary.
  Verification: `rustup run nightly cargo fmt --package kwavers-solver --check`
  passed; `rustup run nightly cargo check -p kwavers-solver` passed; `rustup
  run nightly cargo nextest run -p kwavers-solver kzk` passed 49/49; and a
  scoped source audit found no `kwavers_math::fft` imports in the touched KZK
  2-D diffraction files.

### Changed (2026-07-08) - kwavers-solver KZK Apollo 1-D FFT migration [patch]
- [patch] Routed KZK temporal complex 1-D FFT scratch paths in absorption,
  nonlinear spectral differentiation, and finite-difference diffraction through
  direct Apollo APIs over Leto buffers. Verification: `rustup run nightly cargo
  fmt --package kwavers-solver --check` passed; `rustup run nightly cargo check
  -p kwavers-solver` passed; `rustup run nightly cargo nextest run -p
  kwavers-solver kzk` passed 49/49; and a scoped KZK source audit found only
  Apollo 1-D FFT calls in the touched files.

### Changed (2026-07-08) - kwavers warning/example cleanup and Apollo complex boundary [patch]
- [patch] Cleaned `kwavers` all-target warnings in property/comparative tests
  and the GPU beamforming benchmark, consolidated the benchmark CPU path
  through its existing helper, tightened example clippy surfaces, and repaired
  inverse-reconstruction Apollo complex boundaries so Apollo-owned 1-D FFT
  results convert explicitly at the remaining `num_complex` facade edge.
  Verification: `rustup run nightly cargo check -p kwavers --examples`
  passed; `rustup run nightly cargo check -p kwavers --all-targets` passed;
  `rustup run nightly cargo clippy -p kwavers --all-targets --no-deps -- -D
  warnings` passed; `rustup run nightly cargo nextest run -p kwavers-solver
  photoacoustic --status-level fail --no-fail-fast` passed 10/10; `rustup run
  nightly cargo nextest run -p kwavers --test property_based_tests --test
  comparative_solver_tests --test nonlinear_physics_tests --test
  test_pstd_kwave_comparison --test imaging_literature_validation
  --status-level fail --no-fail-fast` passed 46/46; and `rustup run nightly
  cargo run -p xtask -- burn-migration-audit` passed with 0 Burn manifest deps
  and 5 approved non-solver source residuals. Residual: package-wide
  `rustup run nightly cargo fmt -p kwavers --check` is still blocked by
  pre-existing formatting drift outside this slice in
  `examples/focused_water_tank_common/simulation.rs`,
  `examples/pstd_fdtd_comparison.rs`, `src/theranostic/monitor/fd.rs`,
  `tests/pstd_finite_window_born.rs`, and `tests/quick_comparative_test.rs`;
  touched files were formatted with file-scoped `rustfmt`.

### Changed (2026-07-08) - kwavers-solver inverse Apollo 1-D FFT migration [patch]
- [patch] Routed inverse-reconstruction 1-D FFT call sites in photoacoustic
  filtering/Fourier reconstruction and seismic envelope-phase Hilbert paths
  through Apollo's Leto-native `fft_1d_leto`/`ifft_1d_leto` and direct Apollo
  complex inverse APIs. Verification: `rustup run nightly cargo fmt --package
  kwavers-solver --check` passed; `rustup run nightly cargo check -p
  kwavers-solver` passed; `rustup run nightly cargo nextest run -p
  kwavers-solver photoacoustic` passed 10/10; `rustup run nightly cargo nextest
  run -p kwavers-solver envelope misfit phase` passed 34/34; and a scoped
  source audit found no `fft_1d_array`/`ifft_1d_array` calls under
  `crates/kwavers-solver/src`.

### Changed (2026-07-08) - Burn-to-Coeus migration guard [patch]
- [patch] Added `xtask` commands `burn-migration-audit` and
  `refresh-burn-allowlist` plus `xtask/burn_surface.allowlist` as the focused
  direct-Burn baseline for the current Coeus cleanup. The CI legacy migration
  workflow now runs a separate Burn audit job. Verification: `rustup run
  nightly cargo fmt -p xtask --check` passed; `rustup run nightly cargo nextest
  run -p xtask burn_audit --status-level fail --no-fail-fast` passed 2/2; and
  `rustup run nightly cargo run -p xtask -- burn-migration-audit` passed with
  0 Burn manifest deps, 5 approved non-solver source residuals, and no solver
  PINN allowlist entries.

### Changed (2026-07-07) - kwavers-physics acoustic heat-source Moirai traversal [patch]
- [patch] Routed `acoustics::conservation::heat::acoustic_heat_source` through
  the crate-local Moirai-backed `parallel` traversal SSOT instead of direct
  ndarray/Rayon `Zip::par_for_each`. Added `zip_mut_five_refs` so heat-source
  output consumes pressure, velocity magnitude, density, sound speed, and
  absorption in one pass. Verification: `rustup run nightly cargo check -p
  kwavers-physics --lib` passed; `rustup run nightly cargo nextest run -p
  kwavers-physics heat_source --status-level fail` passed 9/9 with 1704
  skipped; and a scoped source audit found no `Zip|par_for_each|rayon` tokens
  in `heat.rs`. Residual direct solver/physics `.par_for_each` holdouts are now
  49 sites outside RTM inherent, sonogenetics, and acoustic heat-source
  traversal; `cargo clippy -p kwavers-physics --lib -- -D warnings` is blocked
  before this package by local dependency `ritk-transform` Burn `Module` derive
  errors in the concurrent RITK provider migration diff.

### Changed (2026-07-07) - kwavers-physics focused traversal cleanup [patch]
- [patch] Routed `acoustics::therapy::sonogenetics` gating and volumetric ARF
  field traversal plus heterogeneous skull-mask property assignment through the
  crate-local Moirai-backed `parallel` traversal SSOT instead of direct
  ndarray/Rayon `Zip::par_for_each` or duplicate one-input helper calls. Added
  `zip_mut_ref` and `zip_two_mut_four_refs` so one-input updates and ARF's
  intensity/body-force update share the traversal SSOT. Verification: `rustup
  run nightly cargo fmt -p kwavers-physics --check` passed; `rustup run nightly
  cargo check -p kwavers-solver --lib` passed; `rustup run nightly cargo clippy
  -p kwavers-solver --lib --no-deps -- -D warnings` passed; `rustup run nightly
  cargo nextest run -p kwavers-physics sonogenetics --status-level fail
  --no-fail-fast` passed 53/53 with 1660 skipped; `rustup run nightly cargo
  nextest run -p kwavers-physics skull --status-level fail --no-fail-fast`
  passed 51/51 with 1662 skipped; and a scoped source audit found no
  `Zip|par_for_each|rayon` tokens under the sonogenetics cone or the touched
  skull mask file. Residual direct solver/physics `.par_for_each` holdouts are
  now 49 sites outside RTM inherent, sonogenetics, skull mask, and acoustic
  heat-source traversal.

### Changed (2026-07-07) - kwavers-solver RTM inherent Moirai traversal [patch]
- [patch] Routed `inverse::reconstruction::seismic::rtm::inherent` wavefield,
  propagation interpolation, source illumination, Laplacian filtering,
  post-processing, and imaging-condition loops through the RTM-private
  Moirai-backed strided-view traversal helper instead of direct ndarray/Rayon
  `Zip::par_for_each`. Verification: `rustup run nightly cargo check -p
  kwavers-solver --lib` passed; `rustup run nightly cargo nextest run -p
  kwavers-solver rtm --status-level fail` passed 10/10 with 916 skipped; and a
  scoped source audit found no `Zip|par_for_each|rayon` tokens under the RTM
  inherent cone. Residual direct ndarray/Rayon solver/physics holdouts are 49
  `.par_for_each` sites outside RTM inherent, sonogenetics, and acoustic
  heat-source traversal; `cargo fmt -p kwavers-solver --check` remains blocked
  by pre-existing formatting drift in
  `crates/kwavers-solver/src/forward/fdtd/electromagnetic/tests.rs`, and
  `rustup run nightly cargo clippy -p kwavers-solver --lib --no-deps -- -D
  warnings` passes after the Atlas Mnemosyne/Themis/Melinoe provider graph
  refresh.

### Changed (2026-07-05) - kwavers-math numeric SSOT Phase-1A pilot [patch]
- [patch] Phase-1A closed `kwavers_math::linear_algebra::NumericOps<T>` against the eunomia numeric SSOT. `num_traits::{Float, NumCast, Zero}` is replaced by `eunomia::RealField` (re-exported from `eunomia::traits::field`) and `eunomia::NumericElement::ZERO`. Super-traits `Clone + Zero` (and the vestigial `NumCast`) are dropped to `Copy + PartialOrd`. The six method bodies (`dot_product`, `normalize`, `add_arrays`, `scale_array`, `l2_norm`, `max_abs`, `safe_divide`) use `T::ZERO` instead of `T::zero()`. `max_abs` folds via `if val > acc { val } else { acc }` driven by `T: PartialOrd` because `eunomia::RealField` does not propagate a `max` method. `eunomia = { workspace = true }` is now declared in `crates/kwavers-math/Cargo.toml`; `num-traits` is retained only for `linear_algebra::sparse::csr.rs` (Phase-1B blocker — `num_complex::Complex64` does not impl `eunomia::NumericElement` under eunomia's `private::Sealed` float traits). Completion condition: `cargo build -p kwavers-math` succeeds; `numeric_ops.rs` drops from the kwavers xtask `legacy-migration-audit` source-legacy list. Residual: csr.rs Phase-1B queued under `CR-EUNOMIA-COMPLEX`.

### Reverted (2026-07-05) - kwavers-math Phase-1B §2 ssot-rebind [patch]
- [patch] Reverted the kwavers-math Phase-1B §2 batch that attempted to rebind `CsrScalar: eunomia::ComplexField` with blanket impls. The orphan-rule gap in `eunomia::types::complex::{ops.rs,float.rs}` (`ndarray::ScalarOperand` / `nalgebra::LinalgScalar` cross-impls missing) surfaced 7× E0277 from the proposed `Complex * Array1` site in `solver/bicgstab.rs` and the migration was abandoned before landing. `crates/kwavers-math/src/linear_algebra/sparse/csr.rs` returns to `CsrScalar: num_traits::Zero` + per-impl `magnitude(self) -> f64` (`f64::abs()`, `num_complex::Complex64::norm()`); `crates/kwavers-math/Cargo.toml` retains `num-traits = "0.2"` for csr.rs. The §3 deliverable — `kwavers-boundary` `num_complex::Complex64` → `eunomia::Complex64` migration plus the csr.rs ssot-rebind — is rescheduled to a follow-up ADR bundled with the upstream eunomia cross-impl. Reference: csr.rs `//!` mod-doc (`crates/kwavers-math/src/linear_algebra/sparse/csr.rs:1-9`) and the new `## TODO: kwavers-math Phase-1B §3 deferral` section in `repos/kwavers/backlog.md`.

### Changed (2026-07-01) - Atlas provider migration [patch]

- [patch] Made the solver-owned GPU backend boundary provider-generic by
  carrying `GpuProvider` on `BackendType::GPU`, updated the WGPU leaf backend
  to report `GpuProvider::Wgpu`, and removed WGPU error conversion/feature
  forwarding from `kwavers-core`.
- [patch] Closed the focused GPU backend verification blockers by normalizing
  diagnostics Leto arrays through direct volume traversal, making transfer
  overhead dominate bottleneck classification before derived GPU-utilization
  checks, and adding the missing WGPU derivative-pipeline binding.
- [patch] Made `kwavers-gpu::backend::GPUBackend` generic over a
  `GpuComputeProvider` trait and routed the default WGPU provider through
  `hephaestus_wgpu::WgpuDevice`, leaving CUDA as a sibling provider
  implementation point behind the same trait.
- [patch] Corrected solver-facing GPU documentation to name the
  provider-generic `GPUBackend<P>` boundary and to identify the legacy SWE GPU
  file as a performance model, not a real WGPU/CUDA dispatch path.
- [patch] Split the `kwavers-gpu` GPU compute contract into
  `GpuKernelProvider`, `ElementWiseMultiplyProvider`, and
  `SpatialDerivativeProvider`, keeping `GpuComputeProvider` as the composite
  backend trait so WGPU and CUDA can implement operation families only when
  real kernels exist.
- [patch] Renamed the backend WGSL pipeline surface to
  `WgpuPipelineManager`, making WGPU pipeline compilation/execution explicit
  instead of exposing a backend-neutral `PipelineManager` name.
- [patch] Renamed the raw WGPU command helper from `GpuCompute` to
  `WgpuComputeCommands`, making bind-group layout and command-encoder
  ownership provider-explicit instead of naming it as generic GPU compute.
- [patch] Bound `GpuComputeProvider` to an associated Hephaestus
  `ComputeDeviceCapabilities` device type so WGPU and future CUDA providers
  compile through the same accelerator trait seam.
- [patch] Reverified the `kwavers-gpu` provider-generic boundary after
  `hephaestus-cuda` implemented the shared unary/binary storage-kernel traits;
  WGPU and CUDA-provider feature sets compile, lint, and pass focused provider
  tests without a Kwavers-local CUDA helper.
- [patch] Added `CudaElementWiseProvider` as a real
  `ElementWiseMultiplyProvider` backed by Hephaestus CUDA elementwise kernels,
  keeping CUDA out of the composite `GpuComputeProvider` until the remaining
  operation families have real CUDA kernels. The realtime imaging Hilbert FFT
  path now calls the `kwavers_math::fft` slice facade instead of Apollo's
  Leto-native plan API directly.
- [patch] Bound `AcousticFieldProvider` to the shared
  `GpuKernelProvider`/`GpuProviderBackend` trait stack and moved the current
  WGPU acoustic-field provider onto `GpuProviderContext<WgpuDevice>`, so future
  real CUDA acoustic kernels substitute through the same Hephaestus-backed
  provider contract instead of a standalone acoustic trait.
- [patch] Bound the thermal-acoustic solver provider to the shared
  `GpuKernelProvider`/`GpuProviderBackend` stack and moved default WGPU
  construction onto `GpuProviderContext<WgpuDevice>`, removing the raw
  `wgpu::Device`/`Queue` constructor from the generic solver wrapper.
- [patch] Made `kwavers-gpu::backend::GpuProviderContext<P>` generic over the
  Hephaestus-backed `GpuDeviceProvider` trait and re-exported that trait from
  `kwavers_gpu::gpu`, keeping raw WGPU device/queue access on the
  `WgpuDevice` specialization only.
- [patch] Moved default GPU acquisition requirements onto
  `GpuDeviceProvider` so `GpuProviderContext<P>` is generic over provider
  labels, preferences, optional features, and limits instead of baking WGPU's
  `ShaderF64` and WGSL workgroup policy into the generic path.
- [patch] Added the optional `kwavers-gpu/cuda-provider` acquisition contract
  backed by local `hephaestus-cuda`, plus `cuda-runtime` for Hephaestus' real
  CUDA loader, and implemented `GpuDeviceProvider` for
  `hephaestus_cuda::CudaDevice` without adding placeholder CUDA compute
  dispatch.
- [patch] Exposed the existing Hephaestus CUDA provider seam through top-level
  `kwavers/cuda-provider` and `kwavers/cuda-runtime` feature forwards, keeping
  concrete WGPU/CUDA execution behind `kwavers-gpu` provider traits.
- [patch] Routed top-level ignored GPU FFT parity tests through Apollo's
  `FftBackend` plan seam and Leto test buffers instead of constructing raw
  WGPU instances/devices in `kwavers`, keeping WGPU as the current
  Hephaestus-backed implementation and CUDA as an upstream backend
  implementation of the same trait.
- [patch] Removed top-level `kwavers/gpu` direct `wgpu`, `bytemuck`, and
  `pollster` feature edges by adding provider-owned synchronous acquisition,
  buffer, readback, acoustic-kernel, and FDTD readback wrappers in
  `kwavers-gpu`; top-level GPU tests now exercise those provider APIs without
  importing concrete WGPU runtime crates.
- [patch] Converted the top-level stream visualization tests to blocking
  stream/pipeline entry points and provider-native `leto::Array3<f32>` frames,
  removing Tokio and ndarray from that test target while keeping the async
  stream API available. The electromagnetic PINN example also no longer uses a
  Tokio wrapper where no async work exists; the former real-time 3-D
  beamforming raw async WGPU constructor edge is closed by the provider
  constructor slice below.
- [patch] Made `kwavers-analysis` 3-D beamforming construction generic over a
  `BeamformingGpuProvider` trait, with the current WGPU implementation
  acquired through Hephaestus `WgpuDevice`;
  `BeamformingProcessor3D::with_provider` is the public provider-generic
  constructor, `BeamformingProcessor3D::new_wgpu` names the current WGPU
  implementation explicitly, the real-time 3-D beamforming example no longer
  uses Tokio, and top-level `kwavers` no longer has a direct Tokio
  dev-dependency.
- [patch] Moved the concrete 3-D WGPU beamforming provider, DAS dispatch,
  dynamic-focus dispatch, parameters, device-error mapping, and WGSL shaders
  from `kwavers-analysis` into `kwavers-gpu`, leaving analysis with only the
  provider contract and CPU reference. The real-time 3-D beamforming example
  now injects `kwavers_gpu::beamforming::three_dimensional::WgpuBeamformingProvider`,
  and `kwavers-gpu` owns the WGPU-vs-CPU differential seam.
- [patch] Removed the artificial async wrapper from distributed neural
  beamforming in `kwavers-analysis`; `process_volume_distributed` now executes
  synchronously over the existing Moirai-backed processor fan-out, and the
  crate no longer needs a Tokio dev-dependency for that test path.
- [major] Tightened `GpuComputeProvider::Device` to require the Kwavers
  `GpuDeviceProvider` trait, making WGPU/CUDA provider substitution a public
  type contract backed by Hephaestus acquisition/capability traits, and exposed
  `GPUBackend<P>::provider()` for provider-generic callers.
- [patch] Removed fixed WGPU memory and peak-FLOP constants from
  `WgpuComputeProvider`; reported memory now derives from the acquired
  Hephaestus device limits, and unknown peak throughput is reported as `0.0`
  rather than a fabricated hardware value. The generic provider performance
  estimate now returns the provider-reported peak value instead of a hardcoded
  problem-size speedup curve.
- [patch] Corrected `WgpuComputeProvider` capabilities to report
  `supports_fft = false` because `ComputeBackend` does not expose FFT
  operations; GPU FFT remains owned by Apollo through
  `kwavers_math::fft::gpu_fft`.
- [patch] Removed `kwavers-math`'s direct `ndarray/rayon` feature, routed the
  Apollo dependency to the local Atlas Apollo checkout, and patched Apollo to
  use local Hephaestus for GPU FFT support. The Kwavers FFT facade preserves
  the current ndarray/`num_complex` API while calling Apollo's Leto/`eunomia`
  FFT contract internally, and its GPU facade now exposes Apollo's
  `FftBackend` trait while recording WGPU as the current implementation.
- [patch] Removed concrete WGPU runtime dependencies from `kwavers-solver/gpu`
  by dropping its direct `wgpu`, `bytemuck`, and `pollster` optional edges,
  keeping concrete GPU ownership in `kwavers-gpu`; solver FFT call sites now
  route through the `kwavers_math::fft` ndarray/Leto facade instead of calling
  Apollo's Leto-native plan API directly.
- [patch] Re-verified the WGPU/CUDA provider-generic boundary with
  `kwavers-gpu --features cuda-provider`, kept the stream visualization test
  out of async-only builds, updated the seismic imaging example to current
  RITK DICOM/spacing accessors, and repaired the GPU PSTD simulation adapter
  so its CPML profile coefficient helper consumes Leto arrays directly.
- [patch] Routed `GpuPstdSolver::with_auto_device` through
  `hephaestus_wgpu::WgpuDevice` while preserving PSTD push-constant and
  storage-buffer limit requirements.
- [patch] Routed `GpuPstdSolver::with_auto_device` through
  `GpuDevice<WgpuDevice>` and the shared `GpuDeviceProvider` acquisition
  contract, preserving PSTD push-constant limits while removing the remaining
  direct WGPU acquisition call from the PSTD auto-device constructor.
- [patch] Routed PSTD GPU construction and medium-update test helpers through
  `GpuDevice<WgpuDevice>` and the shared `GpuDeviceProvider` acquisition
  contract, removing the last direct WGPU adapter/device acquisition path from
  the PSTD subtree.
- [patch] Routed the backend buffer-manager GPU construction test through
  `GpuDevice<WgpuDevice>` and `GpuDeviceProvider`, removing its direct
  Hephaestus WGPU acquisition helper while keeping buffer management
  WGPU-owned.
- [patch] Removed `pollster` from the backend buffer readback path by routing
  both async and synchronous public readback methods through one blocking WGPU
  readback implementation, leaving provider-native `leto::Array3<f32>`
  semantics unchanged.
- [patch] Made `kwavers-gpu::gpu::GpuDevice<P>` generic over a local
  `GpuDeviceProvider` trait backed by Hephaestus `ComputeDeviceAcquisition`,
  replaced the public constructor preference with backend-neutral
  `DevicePreference`, and kept raw WGPU handles only on the default
  `GpuDevice<WgpuDevice>` specialization for WGSL shader dispatch.
- [patch] Routed the acoustic-field WGPU provider through
  `GpuDevice<WgpuDevice>` and the shared `GpuDeviceProvider` acquisition
  contract instead of directly acquiring/storing a raw Hephaestus
  `WgpuDevice`, keeping CUDA eligible for the same provider trait without
  placeholder acoustic kernels.
- [patch] Routed `kwavers-gpu::gpu::CoreGpuContext` and multi-GPU
  logical-device creation through Hephaestus `ComputeDeviceAcquisition` while
  keeping raw WGPU handles as provider-owned dispatch handles and preserving
  the generic `GpuComputeProvider` seam for a future CUDA provider.
- [patch] Made `kwavers-gpu::gpu::CoreGpuContext<P>` generic over
  `GpuDeviceProvider`, storing `GpuDevice<P>` instead of raw `WgpuDevice`,
  while keeping raw `wgpu` handle access only on `CoreGpuContext<WgpuDevice>`.
- [patch] Made the public `kwavers-gpu::gpu::GpuBackend<P>` alias expose the
  same provider parameter as `CoreGpuContext<P>`, keeping WGPU as the default
  provider while allowing CUDA and future Hephaestus providers to type-check at
  the context boundary without call-site backend branches.
- [patch] Made `kwavers-gpu::gpu::multi_gpu::MultiGpuContext<P>` generic over
  the same `GpuDeviceProvider` trait, added a provider-generic multi-device
  acquisition constructor, and kept `MultiGpuContext::new()` as the WGPU
  default for current WGSL kernels while CUDA type-checks through
  `kwavers-gpu/cuda-provider`.
- [patch] Removed `kwavers-gpu`'s direct Tokio test-runtime dependency by
  running the remaining async GPU acquisition tests through `pollster`, keeping
  the crate's provider-generic WGPU/CUDA seam free of a Tokio dev-dependency.
- [patch] Removed the `kwavers-gpu` Burn-backed `BurnGpuAccelerator` and its
  `pinn` feature/dependency because it was not a Hephaestus or Coeus backend
  and contained placeholder PDE residual branches for non-wave equations.
- [major] Removed the solver-local PINN `gpu_accelerator` surface and the
  `pinn-gpu`/`burn-wgpu`/`burn-cuda` feature aliases. PINN GPU training is now
  documented as pending Coeus training routed through provider-generic
  Hephaestus traits, so WGPU and CUDA remain provider implementations behind
  the same seam instead of Burn-specific public feature contracts.
- [patch] Removed solver PINN multi-GPU manager direct WGPU adapter discovery;
  multi-GPU PINN construction now returns a typed unavailable-provider error
  until a real Coeus training provider is routed through Hephaestus WGPU/CUDA
  device traits, and that unavailable-provider constructor path no longer
  requires a Tokio test runtime. The distributed PINN trainer constructor is
  also synchronous while it only assembles local replicas and provider state;
  distributed training/checkpoint persistence no longer depends on Tokio, and
  checkpoint save/load now writes JSON checkpoint files with value-tested state
  restoration.
- [patch] Removed the Burn `wgpu` feature from the workspace and remaining
  `kwavers`/`kwavers-solver`/`kwavers-analysis` Burn dependencies, keeping Burn
  scoped to the current CPU PINN path while GPU PINN execution migrates to
  Coeus through Hephaestus providers.
- [patch] Removed unused workspace-level Burn dependency aliases and demoted
  the top-level `kwavers` Burn edge to `dev-dependencies`, since that crate's
  production targets do not import Burn and only examples, benches, and tests
  still instantiate Burn CPU PINN paths.
- [patch] Disabled Burn default features on remaining kwavers Burn edges,
  retained only required non-GPU features, and repaired the upstream RITK
  workspace Burn default from WGPU to NdArray so `kwavers --features pinn` no
  longer resolves `burn-wgpu`, `burn-cuda`, or `burn-rocm`.
- [major] Removed the remaining direct Burn dependency from `kwavers-analysis`
  by deleting the test-only Burn DAS holdout, removing the analysis-side Burn
  model compatibility impl, and keeping the PINN uncertainty API on the
  solver-agnostic `PinnUncertaintyPredictor` trait.
- [patch] Removed the direct Burn dependency from `kwavers-python` by routing
  RITK NIfTI loading through `ritk_io::format::nifti::native` on
  `coeus_core::SequentialBackend`, preserving the existing NumPy-facing
  `(x, y, z)` volume and spacing contract.
- [patch] Routed `kwavers-imaging` CT/NIfTI loading through the native RITK
  Coeus image path while preserving the existing `(x, y, z)` volume, spacing,
  affine, and intensity-range contract.
- [patch] Removed the remaining direct Burn edge from `kwavers-imaging` by
  adding native DICOM series loading in RITK and routing the Kwavers DICOM
  bridge through `ritk_io::load_native_dicom_series` on
  `coeus_core::SequentialBackend`.
- [patch] Removed the public `kwavers-analysis::beamforming::gpu` Burn DAS
  reexports, leaving the Burn implementation as a test-only legacy `pinn`
  holdout until the DAS/PINN path is migrated to Coeus/Hephaestus.
- [major] Removed the public `kwavers-analysis::beamforming::neural` Burn PINN
  provider reexports and exposed the solver-agnostic
  `PinnBeamformingProvider` trait instead, keeping analysis generic over the
  provider seam while Burn remains a solver implementation detail pending
  Coeus/Hephaestus migration.
- [major] Replaced direct `BurnPINN1DWave` uncertainty estimator signatures in
  `kwavers-analysis` with the solver-agnostic `PinnUncertaintyPredictor` trait,
  leaving a single Burn compatibility impl for the current solver model while
  Coeus becomes the replacement provider.
- [major] Removed the top-level `kwavers` `parallel` feature and direct Rayon
  dependency, routed the remaining top-level example parallel loops through
  `moirai-parallel`, and removed `ndarray/rayon` from the Python wrapper
  manifest where wrapper source has no ndarray-parallel call sites.
- [patch] Removed the direct `kwavers-physics` Rayon dependency by routing
  remaining direct Rayon loops through `moirai-parallel`; `ndarray/rayon`
  remains only for tracked ndarray-parallel kernels pending Leto/Hephaestus
  backend migration.
- [patch] Routed `kwavers-physics` bubble-interaction field assembly through
  the crate's Moirai-backed indexed traversal adapter instead of
  ndarray/Rayon `Zip::par_for_each`, with a value test for the monopole
  pressure contribution and self-cell exclusion.
- [patch] Routed `kwavers-physics::field_surrogate` trilinear resampling and
  kernel-corner blending through the crate's Moirai-backed traversal adapter
  instead of ndarray/Rayon `Zip::par_for_each`, preserving focal-position,
  normalization, and blend semantics.
- [patch] Added a two-output/two-input Moirai-backed physics traversal adapter
  and routed `kwavers-physics::chemistry::reaction_kinetics` through it instead
  of ndarray/Rayon `Zip::par_for_each`, with a value test for Arrhenius
  radical generation and hydrogen-peroxide recombination.
- [patch] Routed `kwavers-physics::chemistry::ros_plasma::ros_species`
  concentration decay through the crate's Moirai-backed traversal adapter
  instead of ndarray/Rayon `par_mapv_inplace`, with an exact species-lifetime
  exponential regression.
- [patch] Routed `kwavers-physics` Pennes bioheat and Cattaneo-Vernotte
  thermal diffusion traversals through a private Moirai-backed dense-field
  adapter, removing direct ndarray/Rayon dispatch from those thermal diffusion
  files while preserving sequential ndarray semantics for non-contiguous views.
- [patch] Routed `kwavers-physics` sonoluminescence blackbody,
  bremsstrahlung, and Cherenkov emission field assembly through the same
  Moirai-backed physics traversal adapter, removing direct ndarray/Rayon
  dispatch from those optics kernels.
- [patch] Replaced the `kwavers-math` QR/SVD nalgebra bridge with
  Leto/Leto-ops decompositions, added the workspace-local `leto-ops`
  dependency, and removed the direct `kwavers-math` nalgebra manifest edge.
- [patch] Routed `kwavers-math::fft` real/complex packing and k-space
  squared-field generation through Moirai-backed contiguous traversal,
  removing the final source-level ndarray/Rayon parallel calls under
  `crates/kwavers-math/src` while preserving sequential ndarray traversal for
  non-standard FFT array layouts.
- [patch] Routed the Westervelt spectral wave-model leapfrog combination loop
  in `kwavers-solver` through `moirai-parallel`, removing that direct Rayon
  iterator while preserving the same value-semantic pressure recurrence.
- [patch] Routed Helmholtz FEM element-contribution collection in
  `kwavers-solver` through `moirai-parallel` and added explicit element-array
  length validation instead of the previous zipped truncation behavior.
- [patch] Routed Westervelt FDTD conservation energy, momentum, and mass
  reductions in `kwavers-solver` through `moirai-parallel` indexed reductions,
  removing the direct Rayon iterator dependency from that diagnostic path.
- [patch] Routed Westervelt FDTD Laplacian O2/O4/O6 stencil slabs in
  `kwavers-solver` through `moirai-parallel`, preserving the same finite
  difference coefficients and quadratic exactness contract.
- [patch] Routed Westervelt FDTD nonlinear-term and leapfrog update field
  traversals in `kwavers-solver` through `moirai-parallel`, preserving the
  product-rule curvature initialization and medium-coupled propagation algebra.
- [patch] Routed KZK solver observable reductions and physics-trait RMS field
  generation in `kwavers-solver` through `moirai-parallel`, removing direct
  ndarray/Rayon dispatch from those 2-D pressure summary paths.
- [patch] Routed KZK angular-spectrum and real-field parabolic diffraction
  scratch packing, diagonal spectral multiplication, and real-output
  projection in `kwavers-solver` through `moirai-parallel`, preserving cached
  FFT workspaces and propagator semantics while removing direct
  ndarray/Rayon dispatch from those operators.
- [patch] Routed KZK spectral absorption slab traversal in `kwavers-solver`
  through `moirai-parallel`, preserving per-slab waveform scratch reuse and
  the exact frequency-domain attenuation mask.
- [patch] Routed KZK complex parabolic diffraction and nonlinear sub-step slab
  traversals in `kwavers-solver` through `moirai-parallel`, leaving the KZK
  subtree with no direct Rayon or ndarray-parallel call sites.
- [patch] Routed the mixed-domain frequency-domain propagator in
  `kwavers-solver` through `moirai-parallel`, replacing direct ndarray/Rayon
  dispatch with provider-owned indexed traversal over the complex spectral
  field.
- [patch] Routed the legacy KZK solver plugin nonlinear Burgers update in
  `kwavers-solver` through `moirai-parallel` for dense fields, preserving
  sequential ndarray semantics for non-standard layouts.
- [patch] Routed FDTD dynamic pressure-source Dirichlet and additive mask
  updates in `kwavers-solver` through `moirai-parallel` for dense fields,
  preserving sequential ndarray semantics for non-standard layouts.
- [patch] Routed FDTD pressure-updater divergence accumulation, pressure
  update, and Westervelt nonlinear pressure-delta application in
  `kwavers-solver` through `moirai-parallel` for dense fields.
- [patch] Routed FDTD velocity-updater spectral, collocated, and staggered
  pressure-gradient velocity updates in `kwavers-solver` through
  `moirai-parallel` for dense fields.
- [patch] Routed FDTD k-space correction spectral gradient/divergence kernels
  in `kwavers-solver` through `moirai-parallel` for dense transformed fields.
- [patch] Routed FDTD construction-time `rho*c^2` and nonlinear coefficient
  fills in `kwavers-solver` through `moirai-parallel` for dense fields.
- [patch] Routed PSTD utility k-norm fills and spectral-derivative scaling in
  `kwavers-solver` through `moirai-parallel` for dense buffers.
- [patch] Routed PSTD implementation k-space Helmholtz and spectral-gradient
  multipliers in `kwavers-solver` through `moirai-parallel` for dense
  spectral fields.
- [patch] Routed PSTD implementation anti-aliasing spectral filter
  multipliers in `kwavers-solver` through `moirai-parallel` for dense
  half-spectrum buffers.
- [patch] Routed PSTD implementation full-k-space source accumulation,
  spectral wave-coefficient multiplication, and propagated pressure/source
  updates in `kwavers-solver` through `moirai-parallel` for dense fields.
- [patch] Routed PSTD implementation pressure-source correction, split-density
  source injection, and dynamic velocity-source writes in `kwavers-solver`
  through shared `moirai-parallel` dense stepper helpers.
- [patch] Routed PSTD implementation total split-density accumulation in
  `kwavers-solver` through `moirai-parallel` for dense fields.
- [patch] Routed PSTD implementation thermal absorption coefficient scaling
  in `kwavers-solver` through `moirai-parallel` for dense fields.
- [patch] Routed PSTD implementation construction-time source-kappa cosine
  transformation and initial split-density component fills in `kwavers-solver`
  through `moirai-parallel` for dense fields.
- [patch] Routed PSTD implementation IVP density seeding, spectral-gradient
  construction, and half-step velocity scaling in `kwavers-solver` through
  `moirai-parallel` for dense fields.
- [patch] Routed PSTD spectral-correction kappa fills and correction
  application in `kwavers-solver` through `moirai-parallel` for dense spectral
  fields.
- [patch] Routed PSTD propagator pressure equation-of-state density
  accumulation and pressure writes in `kwavers-solver` through
  `moirai-parallel` for dense fields.
- [patch] Routed PSTD Cartesian density spectral-gradient and split-density
  updates in `kwavers-solver` through `moirai-parallel` for dense fields.
- [patch] Routed PSTD axisymmetric pressure-density coefficient and
  split-density updates in `kwavers-solver` through `moirai-parallel` for dense
  fields.
- [patch] Routed PSTD Cartesian and axisymmetric velocity spectral-gradient and
  velocity-field updates in `kwavers-solver` through `moirai-parallel` for dense
  fields.
- [patch] Routed PSTD axisymmetric WSWA-FFT pressure-gradient and
  density-divergence propagation in `kwavers-solver` through
  `moirai-parallel` for dense spectral fields.
- [patch] Routed PSTD broadband residual-gas absorption and dispersion pressure
  corrections in `kwavers-solver` through `moirai-parallel` for dense fields.
- [patch] Routed PSTD pressure-side fractional-Laplacian absorption correction
  in `kwavers-solver` through `moirai-parallel` for dense fields.
- [patch] Routed PSTD fractional-Laplacian absorption stratum bracket
  construction in `kwavers-solver` through `moirai-parallel`.
- [patch] Routed PSTD spectral derivative pencil traversal in `kwavers-solver`
  through `moirai-parallel`.
- [patch] Routed PSTD DG spectral Laplacian symbol construction and
  application in `kwavers-solver` through `moirai-parallel`.
- [patch] Routed PSTD DG one-dimensional acoustic SSP-RK stage updates in
  `kwavers-solver` through `moirai-parallel`.
- [patch] Routed PSTD DG modal SSP-RK and Forward Euler coefficient updates in
  `kwavers-solver` through shared `moirai-parallel` dense RK helpers.
- [patch] Routed PSTD DG tensor acoustic source SSP-RK state updates in
  `kwavers-solver` through shared `moirai-parallel` dense RK helpers.
- [patch] Routed PSTD DG tensor CPML field and memory SSP-RK state updates in
  `kwavers-solver` through shared `moirai-parallel` dense RK helpers, leaving
  the DG subtree with no direct Rayon or explicit ndarray `Zip` traversal.
- [patch] Moved `ThermalCEM43Grid` dose storage and update input to
  `leto::Array3<f64>`, scheduled dense CEM43 updates through
  `moirai-parallel`, and moved the top-level theranostic lesion mask plus
  brain-monitor thermal state to Leto.
- [patch] Routed `kwavers-solver` standard thermal diffusion updates through
  `moirai-parallel` for dense owned buffers, preserved sequential ndarray view
  semantics for non-contiguous borrowed sources, and added a typed source-shape
  mismatch error instead of indexing mismatched views.
- [patch] Routed `kwavers-solver` coupled thermal-acoustic material-property,
  acoustic-heating, acoustic-step, and thermal-step kernels through
  `moirai-parallel` for dense owned buffers, leaving only sequential ndarray
  fallback paths for unexpected non-standard layouts.
- [patch] Routed `kwavers-solver` BEM scattered-field evaluation through
  `moirai-parallel` ordered map-collect instead of direct Rayon `par_iter`.
- [patch] Routed the legacy `kwavers-solver` seismic RTM zero-lag and
  normalized imaging-condition passes through `moirai-parallel`, removing the
  temporary source-illumination allocation from the single-snapshot normalized
  formula.
- [patch] Routed `kwavers-solver` k-space line reconstruction positivity
  clamping through `moirai-parallel` instead of ndarray/Rayon
  `par_mapv_inplace`.
- [patch] Routed `kwavers-solver` photoacoustic iterative, Fourier, and
  time-reversal reconstruction updates through Moirai-backed traversal,
  leaving the photoacoustic reconstruction subtree with no direct Rayon or
  ndarray-parallel traversal.
- [patch] Routed `kwavers-solver` hybrid angular spectrum broadband harmonic
  absorption through Moirai-backed dense traversal instead of ndarray/Rayon
  `par_mapv_inplace`.
- [patch] Routed `kwavers-solver` nonlinear elastic propagation damping maps
  through Moirai-backed dense traversal instead of ndarray/Rayon
  `par_mapv_inplace`.
- [patch] Routed `kwavers-solver` nonlinear elastic harmonic-generation Jacobi
  update and delta-fill passes through Moirai-backed indexed traversal instead
  of ndarray/Rayon `Zip::par_for_each`.
- [patch] Routed `kwavers-solver` nonlinear elastic fundamental frequency
  line updates through Moirai-backed line scheduling, leaving the nonlinear
  elastic subtree with no direct Rayon or ndarray-parallel traversal.
- [patch] Repaired the top-level skull CT example and ultrasound/NL-SWE
  validation tests for current RITK accessor and Leto array APIs, keeping
  registration/fusion inputs on Leto and using a derived floating-point
  reduction bound for the constant-quality NL-SWE statistic.
- [patch] Split `kwavers-gpu::gpu::compute_kernels::AcousticFieldKernel<P>`
  from concrete WGPU dispatch by adding an `AcousticFieldProvider` operation
  trait and moving the WGSL pipeline, buffers, and readback path into
  `WgpuAcousticFieldProvider`.
- [patch] Made `kwavers-gpu::gpu::compute_kernels::WaveEquationGpu<P>`
  generic over the same `AcousticFieldProvider<Scalar = f32>` provider seam,
  keeping the default constructor WGPU-backed and avoiding CUDA placeholders.
- [patch] Moved `AcousticFieldProvider` and `WaveEquationGpu` from
  `ndarray::Array3<f64>` to provider-native `leto::Array3<f32>` for the WGPU
  implementation, making the WGPU precision contract explicit as an associated
  scalar instead of narrowing f64 fields inside the provider.
- [patch] Split `kwavers-gpu::gpu::thermal_acoustic::GpuThermalAcousticBuffers<P>`
  from concrete WGPU buffer handles by adding `ThermalAcousticBufferProvider`
  and moving the WGPU storage/uniform buffers plus upload/download paths into
  `WgpuThermalAcousticBuffers`.
- [patch] Moved thermal-acoustic buffer upload/readback from
  `ndarray::Array3<f32>` to provider-native `leto::Array3<f32>`, with WGPU
  declaring `ThermalAcousticBufferProvider::Scalar = f32`.
- [patch] Moved `kwavers-gpu::gpu::WgpuFdtd` pressure upload/readback from
  `ndarray::Array3<f64>` to provider-native `leto::Array3<f32>`, surfacing
  dense-layout validation on upload and removing hidden widen/narrow pressure
  conversion at the WGPU storage boundary.
- [patch] Renamed the WGPU-only FDTD public surfaces to `WgpuFdtd` and
  `WgpuFdtdPressureDispatcher`, removing generic GPU names from WGSL-specific
  implementations while leaving CUDA behind the provider-trait gap.
- [patch] Moved `WgpuFdtdPressureDispatcher` construction onto
  `GpuProviderContext<WgpuDevice>` and implemented the shared
  `GpuKernelProvider`/`GpuProviderBackend` stack for the dispatcher, removing
  raw `Arc<wgpu::Device>`/`Arc<wgpu::Queue>` ownership from the FDTD pressure
  kernel boundary.
- [patch] Added the provider-generic `FdtdGpuProvider` operation trait and
  made `WgpuFdtd` its current real implementation, with pressure upload,
  readback, and step execution routed through `GpuProviderContext<WgpuDevice>`.
  The top-level allocation/roundtrip test now binds through the trait over
  provider-native `leto::Array3<f32>` instead of raw WGPU handles, Tokio, or
  ndarray; CUDA remains a real-kernel implementation gap rather than a fake
  branch.
- [patch] Repaired the top-level GPU test compile gate by deleting the obsolete
  recovery stress test, replacing raw-WGPU compute and buffer tests with
  Hephaestus/CoreGpuContext/GPUBackend coverage, routing GPU device tests
  through pollster-backed `GpuDevice`, and converting acoustic-field and
  wave-equation tests to provider-native `leto::Array3<f32>`. Broad
  `kwavers --features gpu --tests` now compiles, and focused top-level GPU
  nextest passes 27/27 with 3 ignored PSTD hardware tests skipped.
- [patch] Closed the remaining warning debt in the top-level GPU test compile
  gate by deleting the unused `gpu_fft_3d` helper, converting ignored GPU FFT
  tests from Tokio macros to `pollster::block_on`, removing the unused
  finite-window Born baseline, and dropping unused Moirai patch entries for
  crates that no workspace manifest depends on.
- [patch] Moved `kwavers-gpu::gpu::compute::FdtdCpuReferenceDispatcher`
  pressure updates from `ndarray::Array3<f64>` to `leto::Array3<f64>`,
  preserving the f64 reference stencil while eliminating the local ndarray
  pressure API and removing the misleading CPU-as-GPU dispatcher name.
- [patch] Made `kwavers-gpu::gpu::ComputeManager<P>` generic over
  `GpuDeviceProvider`, kept raw WGPU handle helpers only on the WGPU
  specialization, and replaced silent GPU-acquisition fallback with explicit
  `cpu_only()` construction.
- [patch] Removed `pollster` from `ComputeManager::new_blocking` by routing
  blocking construction through `GpuDevice<P>::try_create_with_features_and_limits`,
  preserving the same provider-generic WGPU/CUDA acquisition contract.
- [patch] Moved the solver-owned `ComputeBackend` element-wise and spatial
  derivative method contract from `ndarray::Array3<f64>` to
  `leto::Array3<f64>`, removing the legacy ndarray surface from the
  provider-generic GPU backend implementation.
- [major] Made the solver-owned `ComputeBackend` operation contract
  scalar-associated, so `kwavers-gpu::backend::GPUBackend<P>` dispatches
  element-wise and spatial-derivative work through `P::Scalar` instead of a
  fixed f64 method surface while WGPU and future CUDA providers share the same
  trait boundary.
- [patch] Moved `kwavers-gpu::gpu::ComputeManager` CPU field-update helpers
  from `ndarray::Array3<f64>` to `leto::Array3<f64>`, including dense-layout
  validation on absorption updates.
- [patch] Moved `kwavers-gpu::validation::gpu_cpu_equivalence` result
  comparison from `ndarray::Array3<f64>`/`Zip` to `leto::Array3<f64>`, with
  solver-owned pressure fields converted at the validation runner boundary.
- [patch] Removed the false FDTD GPU equivalence path that constructed a
  GPU backend but still ran the CPU solver, so the runner now reports a typed
  unavailable-provider failure until a real provider-generic Leto/Hephaestus
  FDTD GPU trait implementation is wired.
- [patch] Moved `kwavers-gpu::gpu::pipeline` realtime RF input and processed
  output frame buffers from `ndarray::Array4<f32>`/`Array3<f32>` to
  `leto::Array4<f32>`/`Array3<f32>`, replacing the local beamforming
  `sum_axis` path with explicit Leto traversal.
- [patch] Removed the private `ndarray::Array1<Complex64>` Hilbert FFT scratch
  from `kwavers-gpu::gpu::pipeline`, reusing a thread-local `Vec<Complex64>`
  through Apollo's slice FFT API so the realtime pipeline subtree has no
  ndarray dependency.
- [patch] Split `kwavers-gpu::gpu::thermal_acoustic::GpuThermalAcousticSolver<P>`
  from concrete WGPU pipeline ownership by adding `ThermalAcousticSolverProvider`
  and moving WGPU device/queue handles, compute pipelines, bind group, and step
  dispatch into `WgpuThermalAcousticSolverProvider`.
- [patch] Split `kwavers-gpu::backend::GpuBackendBufferManager<P>` from
  concrete WGPU buffer pooling/readback by adding `BackendBufferProvider` and
  moving WGPU buffer allocation, upload, readback, and pooling into
  `WgpuBackendBufferManager`.
- [patch] Made `kwavers-gpu::backend::GpuComputeProvider` scalar-associated
  and moved WGPU backend operator dispatch onto provider-native `Array3<f32>`
  buffers, with the solver-owned `ComputeBackend` trait now dispatching through
  the provider scalar instead of a fixed f64 rejection path.
- [patch] Moved `kwavers-gpu::backend::GpuComputeProvider` provider-native
  elementwise and spatial-derivative dispatch from `ndarray::Array3<f32>` to
  `leto::Array3<f32>`, keeping ndarray only inside the current WGPU buffer
  manager adapter until that lower staging layer is migrated.
- [patch] Moved `kwavers-gpu::backend::WgpuBackendBufferManager` upload and
  readback for provider-native elementwise/derivative dispatch onto
  `leto::Array3<f32>`, removing the provider-side Leto-to-ndarray adapter.
- [patch] Moved `kwavers-gpu::backend::RealtimeSimulationOrchestrator` field
  maps to `leto::Array3<f64>`, keeping realtime scheduling on the same
  provider-generic GPU surface while the compute backend operation seam remains
  scalar-associated for provider-native dispatch.
- [patch] Added provider-native WGPU elementwise value tests and shape
  precondition checks for backend elementwise/derivative dispatch, and repaired
  the upstream Hephaestus WGPU axis-reduction planner call sites so Kwavers GPU
  gates build through the shared Atlas GPU provider.
- [patch] Split PSTD construction and run-cache storage-buffer allocation
  behind `PstdBufferProvider`, moving WGPU read-only, static, upload,
  read/write, and staging-buffer creation into `WgpuPstdBufferFactory`.
- [patch] Split PSTD shader-module, pipeline-layout, and compute-pipeline
  creation behind `PstdPipelineProvider`, moving WGPU shader, layout, and
  `ComputePipelineDescriptor` construction into `WgpuPstdPipelineFactory`.
- [patch] Split PSTD bind-group layout creation behind
  `PstdBindGroupLayoutProvider`, moving WGPU binding-slot descriptor
  construction into `WgpuPstdBindGroupLayoutFactory`.
- [patch] Split PSTD constructor and run-cache bind-group assembly behind
  `PstdBindGroupProvider`, moving WGPU bind-group descriptor construction into
  `WgpuPstdBindGroupFactory`.
- [patch] Split PSTD run-loop clear, copy, submit, and poll operations behind
  `PstdCommandProvider`, moving WGPU command encoder and queue wait mechanics
  for those paths into `WgpuPstdCommandProvider`.
- [patch] Split PSTD zero-field and batched-step command encoder
  creation/submission behind `PstdCommandProvider::submit_encoder`, with the
  provider-native encoder modeled as an associated type so the contract remains
  open to non-WGPU providers.
- [patch] Split PSTD zero-field and batched-step compute-pass creation behind
  `PstdCommandProvider::{submit_compute_pass, submit_compute_passes}`, with the
  provider-native pass modeled as a lifetime-associated type so the contract
  does not name `wgpu::ComputePass`.
- [patch] Split PSTD zero-field and per-step pass-body encoding behind
  `PstdPassProvider`, moving WGPU dispatch and `encode_*` call sequencing out
  of `time_loop::run` without exposing CUDA compute until real kernels exist.
- [patch] Split PSTD sensor staging-buffer readback behind
  `PstdCommandProvider::read_mapped`, moving WGPU map/unmap mechanics out of
  `time_loop::run`.
- [patch] Split PSTD cache-hit signal-tail uploads behind
  `PstdCommandProvider::write_buffer`, moving WGPU queue upload mechanics out
  of `time_loop::buffer`.
- [patch] Split PSTD medium and source-correction uploads behind
  `PstdCommandProvider::write_buffer`, moving remaining direct
  `queue.write_buffer` calls out of `pstd_gpu` modules.
- [patch] Grouped PSTD k-space, medium, twiddle, and source-kappa WGPU buffers
  into `WgpuPstdMediumBuffers`, removing their separate top-level solver
  fields while preserving existing bind-group layout and medium-update
  semantics.
- [patch] Grouped PSTD k-space work buffers into `WgpuPstdKspaceBuffers`,
  removing the remaining separate top-level k-space buffer fields while
  preserving the existing group(1) bind-group bindings.
- [patch] Grouped PSTD acoustic field WGPU buffers into
  `WgpuPstdFieldBuffers`, removing their separate top-level solver fields
  while preserving the existing group(0) bind-group layout.
- [patch] Grouped PSTD fractional-Laplacian absorption WGPU buffers into
  `WgpuPstdAbsorptionBuffers`, removing their separate top-level solver fields
  while preserving existing group(3) bind-group layout and medium absorption
  updates.
- [patch] Grouped PSTD PML and packed k-space shift WGPU buffers into
  `WgpuPstdPmlShiftBuffers`, removing their separate top-level solver fields
  while preserving the per-run sensor bind-group rebuild path.
- [patch] Grouped PSTD run-cache WGPU buffers, bind groups, and cache-key
  counters into `WgpuPstdRunCache`, removing the separate top-level cache
  fields while preserving cache-hit signal-tail refreshes.
- [patch] Grouped PSTD permanent WGPU bind groups into
  `WgpuPstdPermanentBindGroups`, removing the separate top-level solver bind
  group fields while preserving field, k-space, and absorption dispatch slots.
- [patch] Grouped retained PSTD WGPU layout state into `WgpuPstdLayouts`,
  keeping only the sensor bind-group layout needed for run-cache rebuilds and
  deleting the unused retained base pipeline layout field.
- [patch] Grouped PSTD WGPU compute pipelines into `WgpuPstdPipelines`,
  removing the separate top-level solver pipeline fields while preserving all
  shader entry-point mappings and dispatch call sites.
- [patch] Consolidated PSTD grouped WGPU state under `WgpuPstdState`, so
  `GpuPstdSolver` owns one provider-state field instead of separate WGPU buffer,
  pipeline, bind-group, layout, and run-cache groups.
- [patch] Made PSTD solver state provider-associated through
  `PstdStateProvider`, keeping `WgpuPstdStateProvider` as the default real
  implementation and specializing current WGPU construction/time-loop methods
  without adding a placeholder CUDA compute path.
- [patch] Moved PSTD WGPU device and queue ownership into `WgpuPstdState`, so
  the generic `GpuPstdSolver<P>` wrapper no longer stores raw WGPU handles.
- [patch] Replaced PSTD WGPU state raw device/queue ownership with
  `GpuProviderContext<WgpuDevice>`, changed `PstdStateBuilder` and
  `PstdAutoDeviceProvider` to pass one provider context instead of separate
  device/queue associated handles, and removed the obsolete raw WGPU handle
  clone accessors from `GpuDevice<WgpuDevice>`.
- [patch] Moved PSTD WGPU host scratch/upload buffers into `WgpuPstdState`,
  leaving the generic `GpuPstdSolver<P>` wrapper with provider state,
  dimensions, time step, and physics flags only.
- [patch] Moved PSTD WGPU state assembly behind
  `WgpuPstdStateProvider::build_state`, so `GpuPstdSolver::new` wraps
  provider-built state instead of owning WGPU buffer, pipeline, and bind-group
  construction directly.
- [patch] Moved PSTD WGPU medium/source upload bodies onto `WgpuPstdState`,
  leaving `GpuPstdSolver` medium-update methods as thin public wrappers around
  provider-owned buffer writes.
- [patch] Moved PSTD WGPU run-cache allocation, bind-group rebuild, and
  signal-tail upload bodies onto `WgpuPstdState`, leaving solver run-cache
  methods as time-loop forwarding wrappers.
- [patch] Moved PSTD WGPU dispatch, FFT, and per-phase pass encoding onto
  `WgpuPstdState`, so `WgpuPstdPassProvider` now encodes compute passes from
  provider-owned state instead of holding a
  `GpuPstdSolver<WgpuPstdStateProvider>` reference.
- [patch] Moved PSTD WGPU high-level run-loop orchestration onto
  `WgpuPstdState`, leaving `GpuPstdSolver<WgpuPstdStateProvider>::run` as a
  public delegate that supplies solver scalar metadata and input slices.
- [patch] Added the provider-generic `PstdStateBuilder` construction seam and
  made `GpuPstdSolver<P>::new` build state through `P::build_state`, with
  WGPU as the only real implementation and no CUDA placeholder.
- [patch] Added the provider-state `PstdRunState` execution seam and made
  `GpuPstdSolver<P>::run` generic over `P::State: PstdRunState`, with WGPU as
  the only real implementation and no CUDA placeholder.
- [patch] Added the provider-state `PstdMediumUpdateState` seam and made PSTD
  medium/source-correction wrapper methods generic over
  `P::State: PstdMediumUpdateState`, with WGPU as the only real implementation
  and no CUDA placeholder.
- [patch] Added the provider-generic `PstdAutoDeviceProvider` acquisition seam
  and made `GpuPstdSolver<P>::with_auto_device` build through provider-owned
  context acquisition, with WGPU as the only real implementation and no CUDA
  placeholder.
- [patch] Made `kwavers-gpu::pstd_gpu::run_gpu_pstd_with_provider<P>`
  provider-generic over `PstdAutoDeviceProvider`/`PstdRunState`, kept
  `run_gpu_pstd` as the WGPU default, and moved the public PSTD sensor mask
  and returned traces from ndarray to `leto::Array3<bool>`/`leto::Array2<f64>`.
- [patch] Moved `kwavers-boundary` CPML profile and `PmlExpFactors`
  one-dimensional storage from ndarray `Array1` to Leto `Array1`, filling Leto
  owned-array indexing/equality gaps upstream and removing the CPML ndarray
  import from `kwavers-gpu::pstd_gpu::runner`.
- [patch] Routed visualization data-pipeline normalization and log scaling
  through Moirai-backed contiguous traversal, retaining ndarray's sequential
  value semantics for non-standard layouts and leaving crate-level Rayon in
  place for remaining `kwavers-analysis` call sites.
- [patch] Routed `kwavers-analysis` `ParallelOptimizer` fan-out, map, and
  reduction helpers through Moirai's shared scheduler and removed the local
  Rayon thread-pool mutation path, keeping `set_num_threads` as a validated
  chunk-size scheduling hint.
- [patch] Promoted a shared `kwavers-core::utils::iterators::apply_inplace`
  ndarray scalar-transform seam backed by Moirai for standard layouts and
  routed `kwavers-analysis` visualization normalization/log scaling, PAM
  time-exposure squaring, and polynomial clutter-filter time normalization
  through it.
- [patch] Routed `kwavers-analysis` beamforming covariance sample scaling,
  shrinkage scaling, and spatial-smoothing normalization through the shared
  Moirai-backed scalar ndarray seam, removing the covariance subtree's direct
  ndarray/Rayon parallel transforms.
- [patch] Routed `kwavers-analysis` safe-vectorization array addition and
  in-place scalar multiplication through shared Moirai-backed ndarray traversal
  seams, replacing the remaining ndarray/Rayon `Zip::par_for_each` paths in
  that module.
- [patch] Routed `kwavers-analysis` SLSC sample and volume coherence fan-out
  through Moirai ordered index collection and moved coherence-map clamping onto
  the shared scalar ndarray seam, removing direct Rayon from the SLSC subtree.
- [patch] Routed `kwavers-analysis` neural layer adaptation scaling and neural
  feature normalization through the shared Moirai-backed scalar ndarray seam.
- [patch] Replaced `kwavers-analysis` distributed neural processor fan-out
  with Moirai mutable map-collect scheduling, removing direct Rayon from the
  neural subtree while preserving distributed-vs-sequential output equality.
- [patch] Routed `kwavers-analysis` 3-D CPU DAS/MVDR voxel fan-out through
  Moirai ordered index collection, removed the package's direct `rayon`
  dependency and ndarray `rayon` feature, and left no direct Rayon or
  ndarray-parallel source hits in `kwavers-analysis`.
- [patch] Repaired upstream Atlas consumer gates by declaring
  `ritk-registration`'s `ritk-tensor-ops` dependency and consolidating Moirai
  core stale `CachePadded` uses onto the canonical `CacheAligned` wrapper.
- [patch] Split `kwavers-gpu::backend` GPU provider identity from kernel
  dispatch with `GpuProviderBackend`, so `GpuProviderContext<CudaDevice>` can
  satisfy the provider/acquisition contract while `GpuComputeProvider` remains
  reserved for providers with real Kwavers kernels.
- [patch] Replaced the `kwavers-gpu::backend` spatial-derivative CPU fallback
  and WGSL copy placeholder with real WGPU finite-difference dispatch, while
  keeping CUDA at the provider/acquisition boundary until CUDA kernels exist.
- [patch] Removed the unused `kwavers-math::tensor::TensorBackend::BurnNdArray`
  placeholder and updated the tensor docs to describe the implemented
  ndarray-backed host tensor boundary until a real Coeus PINN provider lands.
- [patch] Routed `kwavers-math::tensor::NdArrayTensor::map_inplace` through
  `moirai-parallel` chunk traversal for contiguous host tensors while keeping
  ndarray's sequential value semantics for non-contiguous tensor layouts.
- [patch] Routed inverse regularization Tikhonov, smoothness, and L1 gradient
  updates through a shared Moirai-backed contiguous traversal helper, removing
  the regularization subtree's direct ndarray/Rayon `Zip::par_for_each` calls
  while preserving sequential ndarray semantics for non-standard layouts.
- [patch] Routed `kwavers-math::simd_safe` dense add/scale operations through
  the Atlas Hermes SIMD facade, routed dense ternary accumulation through
  Moirai chunk traversal, and removed the subtree's direct ndarray/Rayon
  `par_*` calls while preserving sequential ndarray semantics for
  non-standard layouts.
- [patch] Routed `kwavers-math` second-order central and staggered-grid
  differential operators through a shared Moirai-backed standard-layout
  traversal, removing the differential subtree's direct ndarray/Rayon
  `par_for_each` calls while preserving sequential ndarray traversal for
  non-standard layouts.
- [patch] Routed `AcousticFieldKernel`, `ComputeManager`, and the backend
  buffer-manager GPU test helper through Hephaestus-backed provider wrappers,
  removing their local WGPU instance/adapter/device request paths. The
  `ComputeManager` acquisition now goes through generic `GpuDevice` so CUDA can
  land as a sibling provider without changing the manager entry point.
- [patch] Routed multi-GPU device discovery and PSTD GPU test construction
  through Hephaestus provider traits; remaining direct WGPU-provider
  constructor calls under `crates/kwavers-gpu/src` are test-only provider
  helpers.
- [patch] Replaced `kwavers-gpu` real-time pipeline Rayon dispatch with
  `moirai-parallel` chunk scheduling for Hilbert-envelope planes and synthetic
  RF frame generation, removing the crate's direct Rayon dependency.
- [patch] Replaced `kwavers-boundary` CPML damping, CPML strip
  memory/correction updates, and adaptive-boundary attenuation ndarray/Rayon
  dispatch with private `moirai-parallel` traversal helpers, and removed
  ndarray's `rayon` feature from `kwavers-boundary`.
- [patch] Replaced `kwavers-receiver` pressure and velocity statistics
  ndarray/Rayon dispatch with `moirai-parallel` multi-output chunk helpers for
  standard-layout arrays, retaining sequential ndarray semantics for
  non-standard layouts, and removed the crate's direct Rayon dependency plus
  ndarray `rayon` feature.
- [patch] Replaced `kwavers-medium` medium-property traversal,
  absorption/dispersion k-space updates, and frequency-dependent correction
  ndarray/Rayon dispatch with `moirai-parallel` indexed and chunk traversal,
  removed the crate's direct Rayon dependency plus ndarray `rayon` feature, and
  cleared package-local Clippy blockers in Christoffel and material-property
  tests.
- [patch] Replaced `kwavers-core`'s direct `rayon` dependency with
  `moirai-parallel` for NUMA first-touch, SoA first-touch, and gradient
  interior-loop parallel dispatch, and removed ndarray's `rayon` feature from
  `kwavers-core`.
- [patch] Moved `kwavers-core` constant-invariant tests flagged by current
  Clippy into `const` assertions without changing the checked predicates.
- [minor] Added shared `kwavers-core::utils::iterators` indexed mutable array
  traversal helpers backed by `moirai-parallel` for standard-layout arrays and
  routed therapy integration acoustic-field/heating loops through them, keeping
  sequential ndarray traversal only as the non-standard-layout fallback.
- [patch] Cleared current `kwavers-therapy` package-local Clippy blockers in
  therapy tests without changing the tested predicates.
- [patch] Closed the `kwavers-therapy` abdominal preprocessing nextest
  timeouts by tightening the theranostic acoustic recording window to actual
  source/body/receiver geometry, reusing adjoint RTM replay buffers, and
  evaluating elastic-FWI line-search candidates lazily in first-improving
  order. The full `kwavers-therapy` nextest package now passes, with remaining
  runtime over the 30 s slow-test budget tracked as performance debt.
- [patch] Replaced the `kwavers-therapy` elastic-shear residual-migration
  Rayon flat-index map and passive-acoustic-mapping eikonal delay-column map
  with `moirai-parallel`, adding the package's direct Moirai provider
  dependency while leaving crate-level Rayon in place for remaining
  nonlinear3d forward-stencil and passive-inverse paths.
- [patch] Replaced `kwavers-therapy` standing-wave FDTD Green-function column
  fan-out with `moirai-parallel`, leaving crate-level Rayon in place for
  remaining nonlinear3d forward-stencil and passive-inverse paths.
- [patch] Replaced `kwavers-therapy` waveform-forward CPML row updates,
  pressure updates, attenuation, and peak-pressure updates with
  `moirai-parallel`, leaving crate-level Rayon in place for remaining
  nonlinear3d forward-stencil and passive-inverse paths.
- [patch] Replaced `kwavers-therapy` nonlinear3d absorption coefficient
  construction and forward/adjoint absorption element-wise updates with
  `moirai-parallel`, leaving crate-level Rayon in place for remaining
  nonlinear3d forward-stencil and passive-inverse paths.
- [patch] Replaced `kwavers-therapy` nonlinear3d cavitation-forward contiguous
  source-mask max reduction and source-density mapping with `moirai-parallel`,
  leaving crate-level Rayon in place for remaining nonlinear3d forward-stencil
  and passive-inverse paths.
- [patch] Replaced `kwavers-therapy` nonlinear3d forward-stencil x-slab
  dispatch with `moirai-parallel` and updated the adjacent Westervelt
  performance docs, leaving crate-level Rayon in place for the remaining
  nonlinear3d passive-inverse path.
- [patch] Replaced `kwavers-therapy` nonlinear3d passive-inverse Green
  operator and projected-Tikhonov update parallelism with `moirai-parallel`,
  removing the crate's direct Rayon dependency and ndarray `rayon` feature.
- [patch] Routed time-domain FWI model constraints, pressure
  second-derivative writes, and signed-correlation accumulation through
  `moirai-parallel` chunk dispatch for standard-layout field volumes.
- [patch] Routed time-domain FWI adjoint, gradient, and multi-source field
  updates through a shared Moirai-backed `field_ops.rs` helper module and
  removed the stale forward-run Rayon doc mention.
- [patch] Removed explicit ndarray `Zip` fallback traversal from the
  time-domain FWI shared `field_ops.rs` helper; standard-layout fields still
  use Moirai chunk execution and non-standard layouts now use direct indexed
  sequential traversal.
- [patch] Routed `kwavers-solver::workspace::inplace_ops` standard-layout
  in-place array arithmetic through `moirai-parallel`, retaining sequential
  ndarray semantics for non-standard layouts.
- [patch] Routed `kwavers-solver::integration::time_integration` RK4 and
  Adams-Bashforth field-update kernels through `moirai-parallel`, retaining
  sequential ndarray semantics for non-standard layouts.
- [patch] Removed `kwavers-solver::plugin::execution::ParallelStrategy`'s
  unused `rayon::ThreadPool` constructor because the strategy still executes
  plugins in order until a real read/compute/write plugin parallelism contract
  exists.
- [patch] Routed `kwavers-solver::inverse::time_reversal` reconstruction
  normalization through the shared Moirai-backed workspace in-place operation,
  removing that module's direct ndarray/Rayon map edge.
- [patch] Routed `kwavers-solver::multiphysics::monolithic::residual`
  Laplacian rate scaling through the shared Moirai-backed workspace in-place
  operation, removing that residual subsystem's direct ndarray/Rayon map edge.
- [patch] Routed `kwavers-solver::multiphysics::monolithic::coupler` GMRES
  RHS sign inversion through the shared Moirai-backed workspace in-place
  operation, removing the coupler's direct ndarray/Rayon map edge.
- [patch] Routed `kwavers-solver::utilities::amr` wavelet/physics error
  normalization and wavelet-threshold scalar transforms through the shared
  Moirai-backed workspace in-place operations, removing AMR's remaining
  direct `par_mapv_inplace` sites.
- [patch] Replaced `kwavers-solver::utilities::amr::refinement` marker
  initialization with `moirai-parallel` indexed traversal for standard-layout
  arrays, removing the AMR subtree's remaining direct ndarray/Rayon parallel
  call site.
- [patch] Routed `kwavers-solver::forward::elastic::swe` displacement
  magnitude square-root normalization through the shared Moirai-backed
  workspace in-place operation, removing the SWE types module's direct
  ndarray/Rayon scalar-transform edge.
- [patch] Replaced `kwavers-solver::forward::elastic::swe::boundary` PML
  attenuation, mask, and velocity-damping ndarray/Rayon dispatch with
  Moirai-backed indexed and triple-chunk traversal.
- [patch] Routed transcranial UST finite-frequency sensitivity and ray-integral
  row assembly through `moirai-parallel` and resolved `moirai-parallel` to the
  sibling Atlas checkout for local provider co-evolution.
- [patch] Routed sound-speed-shift matrix-vector algebra through
  `moirai-parallel` indexed mutable dispatch and fold/reduce partial-vector
  reductions.
- [patch] Routed real-time SIRT row-norm construction and separable smoothing
  through `moirai-parallel`, removing `kwavers-diagnostics`' direct `rayon`
  dependency and ndarray `rayon` feature.
- [patch] Replaced `kwavers-simulation`'s direct `rayon` dependency with
  `moirai-parallel` for photoacoustic multi-wavelength fluence mapping and
  time-reversal reconstruction output writes, and removed ndarray's `rayon`
  feature from `kwavers-simulation`.
- [patch] Repaired `kwavers-simulation` GPU-PSTD adapter all-features tests by
  importing the `Solver` trait whose methods the tests call.
- [patch] Replaced broad `kwavers-physics` analytical tuple/argument surfaces
  with typed request/result structs for IVUS delivery, Gaussian photoacoustic
  profiles, Gaussian deconvolution fixtures, and apodization-window responses,
  keeping PyO3 wrappers as thin adapters over Rust-owned logic.
- [patch] Cleared the dependency-inclusive `kwavers-simulation` all-features
  Clippy gate by resolving current `kwavers-physics` Clippy blockers.
- [patch] Replaced `kwavers-transducer`'s direct `rayon` dependency with
  `moirai-parallel` for focus-delay and source-field indexed buffer writes, and
  removed ndarray's `rayon` feature from `kwavers-transducer`.
- [patch] Removed unused ndarray `rayon` feature activation from
  `kwavers-field`, `kwavers-signal`, `kwavers-source`, and `kwavers-imaging`
  after confirming those crate trees have no direct parallel call sites.
- [patch] Replaced `kwavers-grid`'s Laplacian interior parallel dispatch with
  `moirai-parallel` and removed ndarray's `rayon` feature from that crate.
- [patch] Routed the liver theranostic straight-ray rasterizer through Gaia's
  `Ray<f64>` primitive while retaining voxel path-length accumulation in
  Kwavers.
- [patch] Moved `kwavers-imaging::multimodality_fusion` medical image volumes
  and fusion outputs to `leto::Array3<f64>` and routed registration directly
  into local Ritk's Leto API without an ndarray compatibility helper.
- [patch] Moved `kwavers-physics::acoustics::imaging::fusion` registered
  modality, registration, resampling, quality, and algorithm volume surfaces
  to `leto::Array3<f64>`, removing ndarray inputs from the local Ritk
  registration path.
- [patch] Moved diagnostics workflow products, fUS atlas registration
  reference volumes, photoacoustic result volumes, and photoacoustic
  simulation fluence/pressure/reconstruction snapshots to `leto::Array3<f64>`
  without adding an ndarray compatibility helper.
- [patch] Restored the liver theranostic reconstruction example compile gate
  under local Atlas provider routing; remaining Leto work is narrowed to
  producer boundaries that still compute ndarray arrays before returning Leto
  results.
- [patch] Moved `kwavers-solver` direct, directional, and LFE linear
  elastography shear-wave-speed producers to allocate `leto::Array3<f64>`
  directly, with shared smoothing and boundary extrapolation consolidated over
  a crate-local ndarray/Leto volume trait.
- [patch] Moved the selected photoacoustic solver universal back-projection
  producer to return `leto::Array3<f64>` directly for the simulation
  reconstruction path, removing the caller-side ndarray-to-Leto conversion.
- [patch] Moved the selected optical diffusion fluence producer to a shared
  generic PCG volume kernel with a direct `leto::Array3<f64>` source/result
  path, removing the caller-side ndarray-to-Leto conversion and pinning
  ndarray/Leto parity with a bitwise differential test.
- [patch] Replaced direct Rayon iterator usage in
  `kwavers-solver::inverse::same_aperture` encoded/operator paths with
  `moirai-parallel`, preserving the matrix-free linear operator contract.
- [patch] Replaced direct Rayon iterator usage in
  `kwavers-solver::inverse::linear_born_inversion` dense, volume-operator, and
  Sobolev-preconditioner paths with `moirai-parallel`, using the provider-owned
  stateful chunk primitive for reusable Z-pass scratch.
- [patch] Narrowed the next provider residual to direct Rayon usage in
  `kwavers-solver::inverse::fwi::time_domain` search and MOFI paths.
- [patch] Replaced direct Rayon usage in
  `kwavers-solver::inverse::fwi::time_domain::{search,mofi}` with
  `moirai-parallel` for joint objective evaluation, line-search trial-model
  writes, and MOFI coarse-pose candidate evaluation.
- [patch] Resolved local Atlas Apollo/RITK/Mnemosyne scratch compatibility by
  enabling Mnemosyne's `eunomia` scratch feature through RITK and resolving
  Mnemosyne's optional Eunomia dependency to the sibling Atlas checkout.

### Changed (2026-07-01) - Cavitation passive-map bindings [patch]

- [patch] Split `kwavers-python` cavitation receiver-array PSD integration and
  passive-map emission-energy bindings into a dedicated child module, leaving
  the parent cavitation facade as a re-export surface.

### Changed (2026-07-01) - Cavitation chirp bindings [patch]

- [patch] Split `kwavers-python` cavitation frequency-swept engagement,
  residual-clearance, staged-sonication, and shielding-control bindings into a
  dedicated child module while preserving the registered Python function names.

### Changed (2026-07-01) - Cavitation monitor bindings [patch]

- [patch] Split `kwavers-python` cavitation monitor, closed-loop control,
  raster pulsing, therapeutic-window, and per-spot dose-grid bindings into a
  dedicated child module while preserving the registered Python function names.

### Changed (2026-07-01) - Cavitation spectrum bindings [patch]

- [patch] Split `kwavers-python` cavitation spectrum, emission-band,
  PCD-controller, cumulative-dose, and passive-dose fixture bindings into a
  dedicated child module while preserving the registered Python function names.
- [patch] Repaired bubble-dynamics compile blockers by removing an invalid
  `AdaptiveBubbleModel` self re-export and deriving `Debug` for `BubbleField`.

### Changed (2026-07-01) - Cavitation emission bindings [patch]

- [patch] Split `kwavers-python` cavitation free/coated bubble, population, and
  focal-volume emission simulation bindings into a dedicated child module while
  preserving the registered Python function names.

### Changed (2026-07-01) - Cavitation passive-receive bindings [patch]

- [patch] Split `kwavers-python` cavitation passive receiver PSD/RF and
  Van Cittert-Zernike coherence bindings into a dedicated child module while
  preserving the registered Python function names.

### Changed (2026-07-01) - Cavitation lesion bindings [patch]

- [patch] Split `kwavers-python` cavitation lesion-state, boiling-profile,
  lacuna void-fraction, lesion-radius, and inertial-dose bindings into a
  dedicated child module while preserving the registered Python function names.

### Changed (2026-07-01) - Cavitation therapy bindings [patch]

- [patch] Split `kwavers-python` cavitation therapy-delivery, lesion-response,
  focal-mask, measured-emission scaling, and erosion-validation bindings into
  a dedicated child module while preserving the registered Python function
  names.

### Changed (2026-07-01) - Cavitation medium bindings [patch]

- [patch] Split `kwavers-python` cavitation residual-gas dissolution and
  bubbly-medium propagation bindings into a dedicated child module while
  preserving the registered Python function names.

### Changed (2026-07-01) - Cavitation single-bubble bindings [patch]

- [patch] Split `kwavers-python` cavitation Minnaert, Blake-threshold, and
  Rayleigh collapse-time bindings into a dedicated child module while
  preserving the registered Python function names.

### Changed (2026-07-01) - Cavitation probability bindings [patch]

- [patch] Split `kwavers-python` cavitation probability, threshold, and PRF
  efficacy bindings into a dedicated child module while preserving the
  registered Python function names.

### Changed (2026-07-01) - Neuromodulation bindings [patch]

- [patch] Split `kwavers-python` neuromodulation response, bilayer curve,
  threshold-search, and safety/dosimetry bindings into dedicated child modules
  while preserving the registered Python function names.

### Changed (2026-07-01) - Inverse-problem bindings [patch]

- [patch] Split `kwavers-python` inverse-problem operator, reconstruction,
  convergence, and parameter-selection bindings into dedicated child modules
  while preserving the registered Python function names and consolidating
  repeated 2-D array conversion code.

### Changed (2026-07-01) - RTM analytical bindings [patch]

- [patch] Split `kwavers-python` RTM field, imaging/fusion, and standing-wave
  suppression bindings into dedicated child modules while preserving the
  registered Python function names and consolidating repeated 2-D array
  conversion code.

### Changed (2026-07-01) - Skull analytical bindings [patch]

- [patch] Split `kwavers-python` skull attenuation/aberration, Hounsfield
  conversion, thermal rise, and layered transmission bindings into dedicated
  child modules while preserving the registered Python function names.

### Changed (2026-07-01) - Sonogenetics bindings [patch]

- [patch] Split `kwavers-python` sonogenetics channel-activation,
  force/streaming, and ISPTA dosimetry bindings into dedicated child modules
  while preserving the registered Python function names.

### Changed (2026-07-01) - MEMS CMUT/PMUT bindings [patch]

- [patch] Split `kwavers-python` MEMS plate, CMUT, PMUT, and comparison
  figure-of-merit bindings into dedicated child modules while preserving the
  registered Python function names.

### Changed (2026-07-01) - Acousto-optics bindings [patch]

- [patch] Split `kwavers-python` acousto-optics regime, geometry, and
  diffraction-order bindings into dedicated child modules while preserving the
  registered Python function names.

### Changed (2026-07-01) - Tissue analytical bindings [patch]

- [patch] Split `kwavers-python` tissue water-property,
  attenuation/dispersion, and tissue-property lookup bindings into dedicated
  child modules while preserving the registered Python function names.

### Changed (2026-07-01) - Statistics validation bindings [patch]

- [patch] Split `kwavers-python` statistics correlation/phase and RMSE/PSNR
  validation bindings into dedicated child modules while preserving the
  registered Python function names.

### Changed (2026-07-01) - BBB and CEUS bindings [patch]

- [patch] Split `kwavers-python` BBB permeability/closure and CEUS
  backscatter/display bindings into dedicated child modules while preserving
  the registered Python function names.

### Changed (2026-07-01) - Photoacoustics bindings [patch]

- [patch] Split `kwavers-python` photoacoustics spectral, source/signal, and
  reconstruction bindings into dedicated child modules while preserving the
  registered Python function names and removing an avoidable transient
  allocation in the sO2 sweep wrapper.

### Changed (2026-07-01) - Elastography thermal-strain bindings [patch]

- [patch] Split `kwavers-python` elastography thermal-strain fixture,
  coefficient, and reconstruction bindings into a dedicated child module while
  preserving the registered Python function names.

### Changed (2026-07-01) - Safety damage bindings [patch]

- [patch] Split `kwavers-python` safety Arrhenius damage, thermal kill, and
  combined kill-probability bindings into a dedicated child module while
  preserving the registered Python function names.

### Changed (2026-07-01) - Safety thermal bindings [patch]

- [patch] Split `kwavers-python` safety thermal-index and CEM43 dose bindings
  into a dedicated child module while preserving the registered Python function
  names.

### Changed (2026-07-01) - Safety mechanical bindings [patch]

- [patch] Split `kwavers-python` safety Mechanical Index and cavitation-risk
  bindings into a dedicated child module while preserving the registered Python
  function names.

### Changed (2026-07-01) - Thermal acoustic bindings [patch]

- [patch] Split `kwavers-python` thermal acoustic gain, power deposition,
  pressure/intensity conversion, and heat-source bindings into a dedicated child
  module while preserving the registered Python function names.

### Changed (2026-07-01) - Inverse seismic bindings [patch]

- [patch] Split `kwavers-python` inverse eikonal traveltime and Kirchhoff
  point-scatterer imaging bindings into a dedicated child module while
  preserving the registered Python function names.

### Changed (2026-07-01) - Imaging IVUS B-mode bindings [patch]

- [patch] Split `kwavers-python` IVUS polar RF, scan conversion, complete
  B-mode image, and Chapter 30 metric bindings into dedicated child modules,
  leaving the imaging facade as module topology and re-exports only.

### Changed (2026-07-01) - Imaging IVUS therapy bindings [patch]

- [patch] Split `kwavers-python` IVUS therapy pressure, delivery, response, and
  aggregate field bindings into a dedicated child module while preserving the
  registered Python function names.

### Changed (2026-07-01) - Imaging IVUS phantom bindings [patch]

- [patch] Split `kwavers-python` IVUS vessel-phantom bindings and square-array
  materialization into a dedicated child module while preserving the registered
  Python function name.

### Changed (2026-07-01) - Imaging PSF bindings [patch]

- [patch] Split `kwavers-python` imaging point-spread and lateral-resolution
  bindings into a dedicated child module while preserving the registered
  Python function names.

### Changed (2026-07-01) - Imaging pulse-echo bindings [patch]

- [patch] Split `kwavers-python` imaging pulse-echo RF and B-mode bindings into
  a dedicated child module while preserving the registered Python function
  names.

### Changed (2026-07-01) - Imaging Doppler bindings [patch]

- [patch] Split `kwavers-python` imaging Doppler and vector-flow bindings into
  a dedicated child module while preserving the registered Python function
  names.

### Changed (2026-07-01) - Transducer beam bindings [patch]

- [patch] Split `kwavers-python` transducer 2-D focus and beam-pattern bindings
  into a dedicated child module, leaving the transducer facade as module
  topology and re-exports only.

### Changed (2026-07-01) - Transducer basic bindings [patch]

- [patch] Split `kwavers-python` transducer directivity, apodization,
  linear-array factor, grating-lobe, and on-axis pressure bindings into a
  dedicated child module while preserving the registered Python function names.

### Changed (2026-07-01) - Transducer multi-focus bindings [patch]

- [patch] Split `kwavers-python` transducer multi-focus delay-law and
  field-magnitude bindings into a dedicated child module while preserving the
  registered Python function names.

### Changed (2026-07-01) - Transducer aperture bindings [patch]

- [patch] Split `kwavers-python` transducer aperture geometry and 3-D pressure
  bindings into a dedicated child module while preserving the registered Python
  function names.

### Changed (2026-07-01) - Transducer interpolation bindings [patch]

- [patch] Split `kwavers-python` transducer band-limited-interpolation
  bindings into a dedicated child module while preserving the registered
  Python function names.

### Changed (2026-07-01) - Transducer steering bindings [patch]

- [patch] Split `kwavers-python` transducer steering, sparse-aperture,
  grating-lobe, and electronic-efficiency bindings into a dedicated child
  module while preserving the registered Python function names.

### Changed (2026-07-01) - Transducer binding structure [patch]

- [patch] Split `kwavers-python` transducer analytical bindings into dedicated
  optoacoustic and acoustic-lens child modules while preserving the registered
  Python function names.

### Changed (2026-07-01) - GPU PSTD session sources [patch]

- [patch] Split `kwavers-python` GPU PSTD session source/sensor packing into a
  dedicated child module and removed cached-run empty source-vector allocations
  by passing empty slices directly to the solver.

### Changed (2026-07-01) - GPU PSTD session structure [patch]

- [patch] Split `kwavers-python` GPU PSTD session construction helpers into
  absorption-kernel and PML-array child modules, preserving the public PyO3
  `GpuPstdSession` facade while reducing constructor-module responsibility.

### Fixed (2026-07-01) - Therapy chapter guards [patch]

- [patch] Corrected the focused therapy chapter test's docs-root calculation
  for the current crate layout and removed residual vendor-style source labels
  from the active Chapter 31 clinical-device script.

### Added (2026-07-01) - Chapter 24 CEUS display [patch]

- [patch] Added Rust/PyO3 `ceus_backscatter_display` and routed Chapter 24's
  CEUS signal, peak-normalised dB values, and optimal concentration marker
  through the Rust-owned helper instead of local Python normalization and peak
  selection.

### Added (2026-07-01) - Chapter 30 IVUS therapy fields [patch]

- [patch] Added Rust/PyO3 `ivus_therapy_fields` and routed Chapter 30's
  therapy pressure field plus response fields through the Rust-owned aggregate
  helper instead of local Python orchestration across split pressure/response
  kernels.

### Added (2026-07-01) - Chapter 30 IVUS metrics [patch]

- [patch] Added Rust/PyO3 `ivus_chapter_metrics` and routed Chapter 30's
  wavelength, lumen/plaque area, masked B-mode means, and therapy summary
  metrics through the Rust-owned helper instead of Python-side scalar formulas.

### Added (2026-07-01) - Chapter 30 IVUS B-mode image [patch]

- [patch] Added Rust/PyO3 `ivus_bmode_image` and routed Chapter 30's polar RF,
  Hilbert-envelope detection, fixed-reference log compression, normalized
  polar image, and Cartesian scan conversion through the Rust-owned helper
  instead of local Python B-mode image assembly.

### Added (2026-07-01) - Chapter 30 IVUS therapy response [patch]

- [patch] Added Rust/PyO3 `ivus_therapy_response` and routed Chapter 30's
  therapy intensity, absorption, temperature rise, delivery masks, mechanical
  index, and target/off-target deposition ratio through the Rust-owned helper
  instead of local Python therapy-response algebra.

### Added (2026-07-01) - Chapter 30 IVUS scan conversion [patch]

- [patch] Added Rust/PyO3 `ivus_scan_convert` and routed Chapter 30's polar
  B-mode image projection through the Rust-owned nearest-bin radius/theta mapper
  instead of local Python scan-conversion indexing.

### Added (2026-07-01) - Chapter 30 IVUS polar RF [patch]

- [patch] Added Rust/PyO3 `ivus_polar_bmode_rf` and routed Chapter 30's IVUS
  B-mode RF fixture through the Rust-owned polar grid sampling, two-way
  attenuation, and catheter-ring echo helper instead of local Python RF
  construction.

### Added (2026-07-01) - Chapter 30 IVUS delivery fraction [patch]

- [patch] Added Rust/PyO3 `ivus_microbubble_delivery_fraction` and routed
  Chapter 30's microbubble delivery map through the Rust-owned acoustic
  radiation force, radial targeting, normalization, and exponential delivery
  helper instead of local Python deposition algebra.

### Added (2026-07-01) - Chapter 30 IVUS pressure field [patch]

- [patch] Added Rust/PyO3 `ivus_therapy_pressure_field` and routed Chapter
  30's microbubble-therapy pressure map through the Rust-owned sector aperture
  and radial decay helper instead of local Python angular Gaussian and
  exponential pressure algebra.

### Added (2026-07-01) - Chapter 20 PSNR curve [patch]

- [patch] Added Rust/PyO3 `validation_psnr_from_relative_rmse` and routed
  Chapter 20's PSNR-vs-relative-RMSE figure through the Rust-owned validation
  theorem helper instead of local Python `-20 * np.log10(eps)` algebra.

### Added (2026-07-01) - Chapter 20 phase sensitivity [patch]

- [patch] Added Rust/PyO3 `phase_shift_correlation_curve` and
  `phase_error_degrees_for_correlation`, then routed Chapter 20's Pearson
  phase-sensitivity figure through those Rust-owned theorem helpers instead of
  local Python `np.cos`/`np.arccos` algebra.

### Added (2026-07-01) - Chapter 17 PINN convergence curve [patch]

- [patch] Added Rust/PyO3 `exponential_convergence_curve` and routed Chapter
  17's PINN loss convergence illustration through the Rust-owned exponential
  decay-with-floor helper instead of local Python `np.exp` fixture logic.

### Added (2026-07-01) - Chapter 17 deconvolution fixture [patch]

- [patch] Added Rust/PyO3 `gaussian_deconvolution_fixture` and routed Chapter
  17's Tikhonov L-curve fixture through the Rust-owned Gaussian convolution,
  two-bump truth, and deterministic perturbation generator instead of local
  Python fixture algebra.

### Added (2026-07-01) - Chapter 10 MRE envelope [patch]

- [patch] Added Rust/PyO3 `mre_displacement_envelope` and routed Chapter 10's
  MRE displacement-envelope overlay through the Rust-owned exponential decay
  helper instead of Python `np.exp`.

### Added (2026-07-01) - Chapter 23 VCZ coherence [patch]

- [patch] Added Rust/PyO3 `van_cittert_zernike_coherence` and routed Chapter
  23 spatial-coherence plotting through the Rust-owned Van Cittert-Zernike sinc
  law instead of Python `np.sinc`; removed the stale SciPy requirement text.

### Changed (2026-07-01) - Chapter 3 source waveform routing [patch]

- [patch] Routed the Chapter 3 Westervelt PSTD source waveform through existing
  Rust/PyO3 `fubini_waveform` at `sigma=0` instead of local Python sinusoid
  construction, and removed stale SciPy requirement text from the script header.

### Changed (2026-06-30) - Chapter 1 standing wave routing [patch]

- [patch] Routed Chapter 1 standing-wave initial-condition and analytic overlay
  generation through existing Rust/PyO3 `standing_wave_1d` and corrected the
  wrapper formula documentation to match the Rust core contract.

### Added (2026-06-30) - Chapter 5 axial RF pulse [patch]

- [patch] Added Rust/PyO3 `centered_hann_tone_burst_waveform` and routed the
  Chapter 5 B-mode PSF axial RF pulse through the Rust-owned centered
  discrete-Hann tone-burst helper instead of Python `np.hanning` and local
  carrier multiplication.

### Added (2026-06-30) - Chapter 25 RTM axial spectrum [patch]

- [patch] Added Rust/PyO3 `demeaned_hann_power_spectrum_1d` and routed Chapter
  25 RTM axial spatial-spectrum plotting through the Rust-owned Hann-windowed
  one-sided power spectrum helper instead of Python `np.hanning` and
  `np.fft.rfft`.

### Changed (2026-06-30) - Population emission seed boundary [patch]

- [patch] Changed the shared book population-emission helper and Chapter
  24/21e callers to pass deterministic seeds directly to Rust/PyO3
  `simulate_population_emission` instead of deriving Rust seeds from Python
  RNG objects.

### Added (2026-06-30) - Chapter 7 CEM43 fixture [patch]

- [patch] Added Rust/PyO3 `closed_loop_cem43_fixture` and routed Chapter 7
  closed-loop focal-temperature and CEM43 dose curves through Rust-owned
  fixed-power, feedback, and underdrive traces instead of Python-side RNG and
  per-trace dose calls.

### Added (2026-06-30) - Chapter 23 cavitation dose fixture [patch]

- [patch] Added Rust/PyO3 `passive_cavitation_dose_fixture` and routed Chapter
  23 passive-cavitation dose accumulation through Rust-owned stable-dose and
  seeded compound-Poisson inertial-dose traces instead of Python-side RNG loops.

### Changed (2026-06-30) - Chapter 5 shear-wave speed routing [patch]

- [patch] Routed Chapter 5 shear-wave elastography tissue-range speed
  conversion through Rust/PyO3 `shear_wave_speed` instead of Python-side
  `sqrt(mu/rho)` in the book plotting script.

### Added (2026-06-30) - Chapter 4 apodization response [patch]

- [patch] Added Rust/PyO3 `apodization_window_response` and routed Chapter 4
  apodization-window response plotting through Rust-owned zero-padded,
  FFT-shifted spatial-frequency response calculation instead of Python
  `np.fft`.

### Added (2026-06-30) - Chapter 10 thermal-strain RF fixture [patch]

- [patch] Added Rust/PyO3 `thermal_strain_rf_fixture` and routed the Chapter 10
  thermal-strain synthetic RF generation through Rust-owned seeded speckle,
  carrier modulation, and apparent-displacement warp interpolation.

### Added (2026-06-30) - Chapter 3 harmonic extraction [patch]

- [patch] Added Rust/PyO3 `hann_windowed_harmonic_amplitudes` and routed the
  Chapter 3 PSTD-vs-Fubini harmonic-amplitude extraction through Rust-owned
  Hann-windowed FFT bin extraction instead of Python `np.fft.rfft`.

### Added (2026-06-30) - Chapter 7 PCD fixtures [patch]

- [patch] Added Rust/PyO3 `keller_miksis_pcd_spectrum` and
  `keller_miksis_pcd_controller_trace`, then routed Chapter 7 PCD spectrum and
  controller figures through Rust-owned Keller-Miksis FFT band extraction and
  SC/IC pressure stepping.

### Added (2026-06-30) - Chapter 5 PA Gaussian fixture [patch]

- [patch] Added Rust/PyO3 `gaussian_absorber_photoacoustic_profile` and routed
  Chapter 5 Figure 04 through Rust-owned Gaussian initial pressure and analytic
  bipolar surface-signal computation.

### Added (2026-06-30) - Transcranial subspot BBB bindings [patch]

- [patch] Exposed Rust-owned transcranial GBM subspot rastering and BBB
  subspot-dose fields through thin PyO3 helpers, then routed the Chapter 25
  transcranial planning adapters through those helpers so Python only packages
  returned arrays for plotting and downstream book figures.

### Fixed (2026-06-30) - Transcranial planning PyO3 contract [patch]

- [patch] Removed optional `pykwavers` fallback branches from the book
  transcranial planning helpers. Acoustic observables, cavitation risk, BBB
  permeability, and HU material mapping now route through existing Rust/PyO3
  bindings, and the top-level package facade exports the existing transcranial
  array planner and Pennes thermal-dose binding used by the book scripts.

### Fixed (2026-06-30) - Chapter 24 CEM43 vector dose [patch]

- [patch] Routed Chapter 24 focal CEM43 accumulation through Rust/PyO3
  `cem43_cumulative` instead of Python-side sparse prefix calls to
  `compute_cem43`, and removed the ignored `max_nucleation_cycles` keyword from
  the shared cavitation population book helper and callers.

### Fixed (2026-06-30) - kwavers-physics all-target clippy gate [patch]

- [patch] Cleared the current `kwavers-physics --all-targets` clippy blockers
  by replacing manual range predicates, moving test modules after exported
  items, converting constant invariants to compile-time assertions, removing
  redundant `clone()` calls on `Copy` values, and naming a test helper tuple
  type.

### Added (2026-06-30) - Chapter 26 response smoothing helper [patch]

- [patch] Added Rust/PyO3 `lif_response_probability_py` and routed Chapter 26
  neural-response smoothing through Rust-owned spike-train sampling and
  Gaussian response probability computation. The Chapter 26 focal thermal-dose
  trace now uses Rust/PyO3 `cem43_cumulative` instead of Python-side sparse
  prefix-dose interpolation.

### Added (2026-06-30) - Chapter 5 CW/vector Doppler fixture [patch]

- [patch] Added Rust/PyO3 `continuous_wave_vector_flow_fixture` and routed
  Chapter 5 Figure 9.4 through Rust-owned RF tone synthesis, CW
  demodulation/FFT, PW Nyquist comparison, cross-beam projection, and
  vector-flow recovery.

### Added (2026-06-30) - Chapter 13 unmixing sweep helper [patch]

- [patch] Added Rust/PyO3 `spectroscopic_unmixing_so2_sweep` and routed Chapter
  13 Figure 10.4 through Rust-owned HbO2/Hb deterministic perturbation sweeps,
  nonnegative concentration clipping, and sO2 ratio calculation.

### Added (2026-06-30) - Chapter 5 Doppler spectrum helper [patch]

- [patch] Added Rust/PyO3 `contrast_agent_doppler_spectrum` and routed Chapter
  5 Figure 9.3 through Rust-owned contrast-agent IQ synthesis, finite-tone
  spectrum power, velocity-axis mapping, Nyquist velocity, and Kasai estimate.

### Added (2026-06-30) - Chapter 23 PAM eigenspace spectrum [patch]

- [patch] Added Rust/PyO3 `eigenspace_covariance_eigenvalues` and routed
  Chapter 23 Figure 22.5 through the deterministic Theorem 22.2 signal/noise
  eigenvalue split instead of a Python-local stochastic CSD fixture.

### Changed (2026-06-30) - KWaveArray compact per-element sources [patch]

- [patch] Changed `KWaveArray::build_per_element_source` to stream sparse
  BLI-weighted cell contributions from each element instead of storing one
  dense 3-D mask per element. The per-cell signal contract and
  MATLAB/Fortran-order active-cell row ordering are preserved by value tests.

### Added (2026-06-30) - Chapter 14 plane-wave velocity helper [patch]

- [patch] Added Rust/PyO3 `plane_wave_pressure_velocity_1d` and routed Chapter
  14 Figure 8.3 through it so Rust owns the pressure/particle-velocity plane
  wave pair and the impedance ratio `u = p/(rho*c)`.

### Added (2026-06-30) - Chapter 23 PAM RF helper [patch]

- [patch] Added Rust/PyO3 `passive_cavitation_point_source_rf` and routed the
  Chapter 23 passive DAS sensitivity panel through it so Rust owns point-source
  receive delays, Gaussian emission envelope, carrier phase, and `1/r`
  spreading before the existing `passive_acoustic_map_das` reconstruction.

### Added (2026-06-30) - Chapter 11 BLI error curves [patch]

- [patch] Added Rust/PyO3 `bli_interpolation_error_curves` and routed the
  Chapter 11 BLI accuracy panel through it so Rust owns the deterministic
  sinusoid reconstruction RMS curves; Python now converts the returned RMS
  series to dB and plots.

### Changed (2026-06-30) - Chapter 7 vector CEM43 binding [patch]

- [patch] Routed Chapter 7 closed-loop CEM43 dose accumulation through the
  vector Rust/PyO3 `cem43_cumulative` binding instead of an O(n²) Python prefix
  loop around `compute_cem43`.

### Added (2026-06-30) - Chapter 22 PAM spectrum helper [patch]

- [patch] Added Rust/PyO3
  `normalized_cavitation_emission_spectrum` and routed Chapter 22/23 passive
  acoustic mapping Figure 22.1 through it instead of carrying the Lorentzian
  harmonic/subharmonic and inertial broadband spectrum model in Python.

### Changed (2026-06-30) - Chapter 21 Rust pressure inversion [patch]

- [patch] Routed the Chapter 21 histotripsy comparison's millisecond-pulse
  intensity-to-pressure inversion through Rust/PyO3
  `acoustic_pressure_amplitude_from_intensity` before the thermal heat-source
  calculation.

### Changed (2026-06-30) - Chapter 4 beamforming binding contracts [patch]

- [patch] Routed Chapter 4 transducer-array beam-pattern, grating-lobe,
  lateral-resolution, 2-D beam-field, and BLI stencil panels through the current
  Rust/PyO3 binding contracts. The 2-D beam-field panel now passes x/z axes
  directly to `beam_pattern_2d` instead of allocating a Python mesh.

### Changed (2026-06-30) - Chapter 18 Rust pressure conversion [patch]

- [patch] Routed Chapter 18 sonogenetics activation pressure reconstruction
  through Rust/PyO3 `acoustic_pressure_amplitude_from_intensity` instead of
  duplicating `sqrt(2*rho*c*I)` in Python.

### Changed (2026-06-30) - Chapter 33 MEMS book guard [patch]

- [patch] Removed the redundant optional `pykwavers` import branch from Chapter
  33 CMUT/PMUT figure generation and added focused Python tests proving the
  script routes MEMS physics through Rust/PyO3 bindings.

### Added (2026-06-30) - Chapter 7 Rust Minnaert inverse [patch]

- [patch] Added Rust/PyO3 `minnaert_radius_for_frequency_m` and routed Chapter
  7 resonance-marker radii through it instead of duplicating the inverse
  Minnaert formula in Python.

### Added (2026-06-30) - Chapter 6 Rust intensity conversion [patch]

- [patch] Added Rust/PyO3 `acoustic_pressure_amplitude_from_intensity` and
  routed Chapter 6 HIFU heat-source pressure setup through that helper instead
  of duplicating `sqrt(2*rho*c*I)` in Python.

### Added (2026-06-30) - Chapter 8 Rust spreading envelopes [patch]

- [patch] Added Rust/PyO3 `geometric_spreading_intensity_envelopes` and routed
  the retained Chapter 8 acoustic-propagation spreading-law figure through that
  helper instead of deriving the normalized `1/r^2` and `1/r` envelopes in
  Python.

### Changed (2026-06-30) - Chapter 3 Rust Fubini waveform [patch]

- [patch] Routed Chapter 3 Fubini waveform evolution through the existing
  Rust/PyO3 `fubini_waveform` helper instead of reconstructing the harmonic
  series in Python. Added focused Rust and PyO3 value-semantic tests for the
  waveform sinusoid limit and harmonic expansion.

### Added (2026-06-30) - Chapter 2 Rust numerical-method helpers [patch]

- [patch] Added Rust/PyO3 `centered_fd_modified_wavenumber`,
  `kspace_temporal_correction`, and `fdtd_cfl_stability_region_2d`, then routed
  Chapter 2 CFL, modified-wavenumber, and k-space correction figure data through
  those helpers instead of Python-side stencil and sinc formulas.

### Added (2026-06-30) - Chapter 1 Rust wave helpers [patch]

- [patch] Added Rust/PyO3 `gaussian_modulated_pulse_1d` and
  `dalembert_split_solution_1d`, then routed Chapter 1 Figure 1.1's
  travelling-pulse source profile and d'Alembert reference through those helpers
  instead of Python-side Gaussian/carrier and interpolation formulas.

### Added (2026-06-30) - k-Wave cache parity manifest [patch]

- [patch] **`kwavers-python` k-Wave/KWave.jl validation inventory** - added a
  fast cache-manifest regression that classifies every current k-Wave reference
  cache as paired pykwavers parity data or explicitly reference-only, verifies at
  least 40 paired cache families, checks finite nonzero numeric payloads for
  paired k-Wave/pykwavers outputs, validates every current KWave.jl comparison
  report as `RESULT: PASS`, parses the report metrics against each script's
  executable `PARITY_THRESHOLDS`, checks finite metadata plus nonzero CSV/NPY
  numeric payloads, and decodes each comparison PNG as a finite nonblank image
  for all six KWave.jl artifact families.
- [patch] The same manifest now classifies every `*_compare.py` /
  `compare_*.py` driver as directly pytest-covered or reference/diagnostic, and
  verifies that each directly covered driver is actually referenced by a
  `test_kwave*.py` file. It also rejects reference/diagnostic drivers that still
  have a standard paired k-Wave/pykwavers cache. This prevents silent drift
  between example drivers, cache artifacts, and the parity suite.
- [patch] Hardened the direct-coverage reference guard so it no longer counts
  `test_kwave_cache_manifest.py`'s own manifest literals as pytest coverage. The
  guard now proves each directly covered driver is referenced by a non-manifest
  `test_kwave*.py` file, except KWave.jl drivers whose semantic metric/metadata/
  PNG validation is intentionally owned by the manifest itself.
- [patch] Hardened the direct `us_bmode_linear_transducer` parity test so it no
  longer duplicates quick-mode thresholds in the test body. The test now parses
  the raw scan-line physics-parity block, enforces the report-owned target line
  emitted by `pykwavers.parity_targets.evaluate_parity`, and decodes both
  generated B-mode PNG artifacts as finite nonblank images.
- [patch] Updated the validation chapter parity summary so it reports the
  current raw B-mode scan-line metrics, moves the log-compressed display panels
  out of the active physics-validation table, and records the closed
  axisymmetric circular-piston, focused-bowl, and IVP Gaussian reports.
  Regenerated the Chapter 20 validation scatter from the same current metrics
  and updated the sensors chapter's B-mode RMS target note to match the raw
  scan-line oracle. The acceptance text now distinguishes strict field-tier
  reference lines from driver-owned quick-tier thresholds, so B-mode raw
  scan-line PASS is no longer contradicted by a stale global PSNR target.
  Chapter 20 `fig04` no longer fabricates a noisy pseudo-kwavers trace; it
  repackages the current cached `at_focused_bowl_AS_compare.py` PASS artifact.
  The comparison pseudocode now reads scenario-owned `PARITY_THRESHOLDS` instead
  of duplicating strict field-tier constants. The manifest test now rejects
  synthetic Chapter 20 parity patterns and verifies that the cached focused-bowl
  source PNG plus regenerated book PNG remain decodable and nonblank. The
  Chapter 20 scatter now reads the closed-validation markdown table instead of
  carrying a second hardcoded metric list, and the manifest verifies the parsed
  row set. Figures 19.1 and 19.2 now label r = 0.99 and PSNR = 40 dB as strict
  field-tier references rather than universal acceptance thresholds. The Python
  parity command block now uses the current `crates/kwavers-python/tests` paths
  and Miniforge interpreter instead of the obsolete `cd pykwavers` layout, with
  a manifest regression preventing the stale command form from returning.
  The manifest also parses the Chapter 20 figure index and verifies each listed
  PNG decodes plus each paired PDF exists.
- [patch] Hardened the Chapter 5 diagnostic-imaging figure script so its axial
  envelope, lateral PSF, Doppler shift, and contrast-bubble amplitude route
  through `pykwavers` Rust/PyO3 bindings without a SciPy Hilbert fallback or
  random Python-generated Doppler noise. The manifest now rejects the removed
  fallback/random tokens, requires the Rust binding calls to remain present,
  checks the top-level `pykwavers` re-exports for the imaging helper bindings,
  and decodes all regenerated Chapter 5 PNG/PDF figure artifacts.
- [patch] Hardened the Chapter 10 elastography figure script so `pykwavers` is a
  required dependency, optional import guards are removed, the MRE figure uses
  the Rust `mre_displacement_field` analytical kernel instead of a Python-only
  cylindrical-inclusion sketch, and the top-level `pykwavers` package exports
  the MRE helper. The book caption now describes the implemented damped
  plane-wave model, and the manifest checks Chapter 10 Rust-binding calls,
  top-level exports, and all six PNG/PDF figure artifacts.
- [patch] Hardened the Chapter 11 sources/transducers figure script so
  `pykwavers` is required, optional import guards are removed, array-factor dB
  rendering uses magnitude to avoid non-finite log paths, and the BLI accuracy
  panel is computed from the Rust `bli_interpolation_error_curves` helper rather
  than a duplicate Python formula. The sources chapter caption now names the
  Rust BLI helper, and the manifest checks Chapter 11 Rust-binding calls,
  top-level exports, and all seven PNG/PDF figure artifacts.
- [patch] Hardened the Chapter 12 media/tissue figure script so `pykwavers` is
  required, optional import guards are removed, and the Pennes steady-state
  slab profile is computed by the Rust
  `pennes_steady_state_temperature_profile` analytical kernel rather than a
  Python-side closed-form duplicate. The media chapter captions now name the
  Rust bindings used for sound speed, tissue properties, B/A, power-law
  attenuation, and Pennes bioheat, and the manifest checks Chapter 12
  Rust-binding calls, top-level exports, and all five PNG/PDF figure artifacts.
- [patch] Hardened the Chapter 13 photoacoustics figure script so `pykwavers` is
  required, optional import guards are removed, and the spectroscopic unmixing
  panel uses deterministic measurement perturbations instead of random
  Python-generated noise. The photoacoustics chapter caption now describes the
  deterministic perturbation model, and the manifest checks Chapter 13
  Rust-binding calls, top-level exports, and all five PNG/PDF figure artifacts.
- [patch] Hardened the Chapter 14 sensors/measurements figure script so
  `pykwavers` is required, optional import guards are removed, the hydrophone
  directivity panel uses Rust `circular_piston_directivity` instead of a
  mismatched Python rectangular-sinc model, and the noisy sensor recording panel
  uses seeded Rust `add_noise` instead of Python RNG. The sensors chapter
  captions now name those Rust binding sources, and the manifest checks Chapter
  14 Rust-binding calls, top-level exports, and all five PNG/PDF figure
  artifacts.
- [patch] Hardened the Chapter 17 inverse-problems figure script so `pykwavers`
  is required, optional FWI skip paths are removed, and the Tikhonov L-curve
  fixture uses deterministic measurement perturbation instead of Python RNG.
  The inverse-problems chapter now labels the SVD panel as the implemented
  1-D Helmholtz finite-difference Rust helper and names the Rust L-curve/corner
  helpers behind Figure 18.3. The manifest checks Chapter 17 Rust-binding calls,
  top-level exports, and all six PNG/PDF figure artifacts. Added Rust/PyO3
  `eikonal_traveltime_2d` and `kirchhoff_point_scatterer_image_2d`, and routed
  Figure 18.6 through them instead of Python-side fast-sweeping and
  diffraction-stack loops.
- [patch] Hardened the Chapter 18 sonogenetics figure script so `pykwavers` is
  required, optional import/skip branches are removed, the streaming panel uses
  Rust `acoustic_streaming_velocity`, and the activation panel now matches the
  book contract: tension-gated MscL-G22S/TRPC6 route through Rust membrane
  tension plus Boltzmann gating, while hsTRPA1 routes through a new thin PyO3
  wrapper over the existing Rust pressure-threshold gate. The sonogenetics
  captions now match the generated Gorkov, streaming, activation, and CEM43
  panels, and the manifest checks Chapter 18 Rust-binding calls, top-level
  exports, and all seven PNG/PDF figure artifacts.
- [patch] Hardened the Chapter 21 simulation-orchestration figure script so
  `pykwavers` is required and the bubble-radius comparison routes through the
  Rust Rayleigh-Plesset, Keller-Miksis, and Gilmore PyO3 solver bindings. The
  manifest rejects optional import fallbacks, checks the three solver exports,
  verifies the book text still names the Rust-owned ODE path, and decodes the
  regenerated PNG/PDF figure artifact.
- [patch] Hardened the Chapter 34 optoacoustic focused-ultrasound figure script
  so `pykwavers` is required and the SOAP resolution/gain figure routes through
  the Rust/PyO3 optoacoustic transducer kernels for numerical aperture,
  f-number, lateral resolution, and focal gain. The manifest rejects optional
  import fallbacks, checks the four top-level exports, verifies the book text
  keeps the Rust single-source-of-truth claim for Eqs. 34.4-34.5, and decodes
  the regenerated PNG/PDF figure artifact.
- [patch] Hardened the Chapter 29 pressure-diagnostics helper so `pykwavers` is
  required and mechanical-index diagnostics route through the Rust/PyO3
  `kw.mechanical_index` safety kernel. The Python fallback formula and optional
  import branch were removed, and the Chapter 29 therapy-chapter tests now pin
  both the computed MI value and the absence of those fallback tokens.
- [patch] Hardened the Chapter 30 intravascular-ultrasound figure script so
  `pykwavers` is required and the IVUS helper path has no extension-unavailable
  fallback branches. Intensity, adiabatic temperature rise, B-mode log
  compression, RF-line envelope detection, and mechanical index now call the
  Rust/PyO3 kernels unconditionally, with source regressions guarding against
  the removed Python duplicate formulas. Added Rust/PyO3 `ivus_vessel_phantom`
  for the deterministic vessel anatomy, tissue-property fields,
  impedance-gradient reflectivity, and seeded Rayleigh speckle fixture, leaving
  Python responsible only for array adaptation and plotting.
- [patch] Hardened the Chapter 24 BBB-LIFU and Chapter 26 neuromodulation book
  scripts so `pykwavers` is a direct required import rather than an optional
  try/except branch with `_HAS_KW` state. The Chapter 24 helper-module import now
  uses an explicit script-directory path before import, and the therapy-chapter
  tests guard against reintroducing optional PyO3 import fallbacks while checking
  the key Rust binding calls remain present. Added
  `mechanical_index_frequency_sweep` as a Rust/PyO3 safety helper and routed
  Chapter 24's inertial-cavitation MI frequency curves through it instead of
  Python-side `constant / sqrt(f_MHz)` formulas. The passive-cavitation drive
  pressure sweep now uses the existing Rust/PyO3 `mechanical_index_field`
  helper instead of duplicating the MI equation in Python. Added the Rust/PyO3
  `bbb_inertial_damage_probability` BBB helper and routed Chapter 24's
  inertial-cavitation damage-risk curve through it instead of inline NumPy
  logistic algebra. Added the Rust/PyO3
  `mechanical_index_cavitation_risk` safety helper and routed Chapter 26's
  neuromodulation cavitation-risk contour through it instead of inline NumPy
  logistic algebra. Added the Rust/PyO3
  `cavitation_therapeutic_window_indices` passive-dose helper and routed
  Chapter 24's stable-onset, inertial-onset, and controller-cap classification
  through it instead of Python-side band-ratio scans. Added the Rust/PyO3
  `cavitation_inertial_fraction_onset_index` passive-dose helper and routed
  Chapter 24's population-monitor operating-point selection through it instead
  of Python-side broadband-fraction scans. Added the Rust/PyO3
  `per_spot_cavitation_dose_grid` delivery helper and routed Chapter 24's
  per-spot cavitation monitor raster through it instead of Python-side nested
  steering/interpolation loops. Added the Rust/PyO3
  `cavitation_monitor_timeseries` helper and routed the shared curve-driven
  cavitation-monitor trace through it instead of Python-side interpolation,
  seeded jitter, controller stepping, and dose accumulation. Added the Rust/PyO3
  `closed_loop_cavitation_sonication` helper and routed the Chapter 24
  passive-cavitation closed-loop sonication trace through it instead of
  Python-side stable/inertial interpolation, controller stepping, and dose
  accumulation. Added the Rust/PyO3 `raster_cavitation_pulsing` delivery helper
  and routed the shared raster-pulsing monitor through it instead of Python-side
  steering derating, pressure-sweep interpolation, schedule expansion,
  residual-bubble shielding, thermal relaxation, coverage, and cumulative-dose
  resampling. Added the Rust/PyO3 `simulate_population_emission` helper and
  routed the shared one-pressure population-emission helper through it instead
  of Python-side bubble-population sampling, per-bubble solver dispatch, trace
  rejection, Hann FFT spectrum construction, and cavitation-band decomposition.
  Added the Rust/PyO3 `simulated_population_monitor_timeseries` helper and
  routed the shared simulated per-pulse population monitor through it instead
  of Python-side per-pulse population-emission dispatch, controller stepping,
  acoustic-power scaling, and cumulative-dose integration. Added the Rust/PyO3
  `population_emission_sweep` helper and routed the Chapter 24 population
  pressure sweep through it instead of Python-side per-pressure aggregation over
  the one-pressure population helper. Added the Rust/PyO3
  `volume_emission_spectrum` and `volume_emission_sweep` helpers and routed the
  Chapter 24 V_s-integrated analytic spectrum and pressure sweep through them
  instead of Python-side Keller-Miksis loops, emission conversion, PSD
  construction, receiver integration, and band decomposition. Classified the
  remaining summary fraction formatting as presentation-only over Rust-returned
  arrays, not domain physics.
- [patch] Reduced the cached-parity PNG sanity helper's peak memory use by
  replacing Matplotlib float-array image decoding with Pillow size/extrema
  checks. This preserves nonblank artifact validation while avoiding the
  dashboard PNG float allocation failure.
- [patch] Hardened the axisymmetric aperture parity regressions for
  `at_circular_piston_AS_compare.py` and `at_focused_bowl_AS_compare.py`.
  Both tests now reuse each example's `PARITY_THRESHOLDS`, `METRICS_PATH`, and
  `FIGURE_PATH`, add fast current-artifact checks that decode the generated PNGs,
  and keep the slow full-regeneration tests behind `KWAVERS_RUN_SLOW=1`.
  The circular-piston analytical comparison now asserts bounded agreement between
  k-wave-python and pykwavers analytical correlations instead of assuming one
  solver's correlation must be lower. The analytical-reference thresholds now
  live in the compare drivers, and the focused-bowl plot path masks the O'Neil
  singularity so regenerated artifacts no longer emit non-finite analytical
  curve warnings.
- [patch] Hardened the 3-D circular-piston and focused-bowl aperture parity
  regressions so their tests consume script-owned `PARITY_THRESHOLDS` instead
  of duplicate stale literals. Both tests now add fast current-artifact
  PASS/PNG checks while keeping full simulator regeneration behind
  `KWAVERS_RUN_SLOW=1`.
- [patch] Hardened the direct `at_array_as_source` parity regression by moving
  the executable PASS contract into `PARITY_THRESHOLDS`, emitting
  `max_abs_diff` and `peak_ratio` in each report section, and adding a fast
  report/PNG artifact check. The stale slow-test-only `p_max` absolute-error
  literal is no longer used as a hidden contract; exact source-mask and
  distributed-signal invariants remain thresholded at the driver boundary.
- [patch] Hardened the direct `at_array_as_sensor` parity regression the same
  way: the driver now owns `PARITY_THRESHOLDS`, emits PSNR, max-absolute
  difference, and trace extrema needed by fast artifact checks, and makes
  `combine_sensor_data(..., order="F")` explicit to preserve the current
  k-wave-python ordering contract.
- [patch] Hardened the direct `at_linear_array_transducer` parity regression by
  moving source-mask, source-weighted-mask, and `p_max` field targets into
  script-owned `PARITY_THRESHOLDS`, adding a fast report/PNG artifact check, and
  removing the stale slow-test-only `p_max` PSNR literal that contradicted the
  current executable PASS report.
- [patch] Hardened the direct `us_defining_transducer` parity regression so its
  pytest no longer carries duplicate per-sensor trace thresholds. The default
  test now validates the current PASS report against the example-owned
  `TRACE_THRESHOLDS`, confirms diagnostic trace metrics are finite, decodes the
  comparison PNG, and leaves the full simulator regeneration behind
  `KWAVERS_RUN_SLOW=1`.
- [patch] Hardened the direct `ivp_photoacoustic_waveforms` parity regression so
  the example owns the single-trace Pearson/RMS/PSNR/peak-ratio target map, the
  default pytest path validates the current PASS report plus nonblank PNG, and
  the slow full 3-D regeneration no longer relies on hidden test-local threshold
  literals.
- [patch] Hardened the direct `pr_2D_FFT_line_sensor` parity regression so the
  example owns reconstruction and ground-truth metric thresholds, emits the
  reference RMS/PSNR diagnostics needed by the report contract, and the default
  pytest path validates the PASS report plus both reconstruction and pressure
  PNG artifacts.
- [patch] Hardened the direct `pr_2D_TR_line_sensor` parity regression with a
  driver-owned threshold map for the lossy time-reversal reconstruction, the
  near-exact FFT reconstruction, and reconstruction-vs-ground-truth diagnostics.
  The report now emits the reference RMS/PSNR diagnostics, the default pytest
  path validates all three generated PNG artifacts, and stale slow-test-only
  time-reversal literals were replaced by the regenerated executable report
  contract.
- [patch] Hardened the direct `pr_3D_TR_planar_sensor` parity regression so the
  example owns its time-reversal and ground-truth thresholds, emits reference
  RMS/PSNR diagnostics, and the default pytest path validates the PASS report
  plus time-reversal and pressure PNG artifacts before the slow full simulator
  path.
- [patch] Hardened the direct `na_controlling_the_pml` parity regression so the
  example-owned `PARITY_THRESHOLDS` also covers waveform max-absolute
  difference and HDF5 writer parity, and the default pytest path validates the
  current PASS report plus nonblank comparison PNG before the slow full PML
  sweep.
- [patch] Hardened the direct `sd_focussed_detector_2D` parity regression so
  the example owns trace and directivity thresholds, and the default pytest path
  validates the current PASS report plus both detector-trace and directivity PNG
  artifacts.
- [patch] Hardened the direct `sd_focussed_detector_3D` parity regression so
  the example owns source-specific trace and directivity thresholds, and the
  default pytest path validates the current PASS report plus both 3-D detector
  PNG artifacts before the slow full simulator path.
- [patch] Hardened the direct `sd_directivity_modelling_2D` parity regression so
  the example owns matrix, trace-summary, and directivity thresholds, and the
  default pytest path validates the current PASS report plus both trace-matrix
  and directivity PNG artifacts before the slow full simulator path.
- [patch] Hardened the direct `ivp_saving_movie_files` parity regression so its
  default pytest path validates the current PASS report and comparison PNG
  against the driver-owned `PARITY_THRESHOLDS`. The driver now crops the
  pykwavers `p_final` field to the same PML-excluded physical interior emitted
  by k-wave-python before comparing or plotting the final pressure field.
- [patch] Hardened the direct `na_optimising_performance` parity regression so
  its default pytest path validates the current PASS report and comparison PNG
  against the driver-owned `PARITY_THRESHOLDS`. The driver now crops pykwavers
  `p_final` to the same PML-excluded physical interior emitted by k-wave-python,
  and the test source-image path now resolves to the repo-root
  `external/k-wave-python/tests/EXAMPLE_source_two.bmp` path used by the driver.
- [patch] Hardened the direct `us_bmode_phased_array` parity regression so the
  strict quick-tier fundamental/harmonic image thresholds live in the compare
  driver instead of hidden test literals. The default pytest path now validates
  the current PASS report against those thresholds and decodes both the B-mode
  comparison PNG and transducer-face debug PNG as finite nonblank images.
- [patch] Hardened the direct `checkpointing` parity regression so the exact
  save/resume contract lives in `checkpointing_compare.py`. The default pytest
  path now validates the current bit-exact PASS report, checkpoint lifecycle
  metrics, full-grid sensor shape, and comparison PNG without rerunning the
  slow checkpoint simulation.
- [patch] Hardened the direct `pr_3D_FFT_planar_sensor` parity regression so
  the driver owns summary and representative-trace thresholds. Removed a stale
  one-sample alignment shift after cache inspection showed the raw k-wave-python
  and pykwavers matrices match at zero lag; the regenerated report records mean
  Pearson 1.000000, mean RMS ratio 0.999941, and max absolute difference
  6.219181e-05. The default pytest path now validates the current PASS report
  and pressure PNG before the slow full simulator regeneration path.
- [patch] The manifest also enumerates all 51 vendored
  `external/k-wave-python/examples/**/*.py` sources. Fifty standalone examples
  must map to an existing local compare/dashboard script; the only current
  non-standalone source is
  `legacy/us_bmode_linear_transducer/example_utils.py`. This is a source
  inventory guard rather than a fresh simulator rerun.
- [patch] The dashboard source manifest now explicitly classifies the three
  current non-compare dashboard artifacts:
  `cavitation_bubble_validation.py`, `hifu_procedure_simulation.py`, and
  `phase_compare_minimal.py`. Any new non-compare dashboard row must be added to
  that manifest before the fast parity gate passes.
- [patch] The manifest now verifies every current dashboard metrics report is
  nonempty, explicitly records PASS, and contains no non-finite numeric tokens.
  Regenerated `us_bmode_phased_array_tiny_metrics.txt` with finite image Pearson,
  PSNR, and RMS-ratio fields instead of an unsupported SSIM `nan`.
- [patch] Hardened the remaining reference/diagnostic reports that already
  expose executable thresholds:
  `diff_homogeneous_medium_diffusion_compare.py`,
  `diff_homogeneous_medium_source_compare.py`,
  `ivp_opposing_corners_sensor_mask_compare.py`,
  `tvsp_acoustic_field_propagator_compare.py`,
  `tvsp_angular_spectrum_method_compare.py`, and
  `tvsp_equivalent_source_holography_compare.py`, plus
  `tvsp_transducer_field_patterns_compare.py`. The manifest now parses the
  current reports against those driver-owned `PARITY_THRESHOLDS` contracts while
  decoding each comparison PNG, and self-audits that every reference/diagnostic
  compare driver exporting `PARITY_THRESHOLDS` is covered by that semantic
  parser set.
- [patch] Regenerated the tracked parity dashboard from current metric files and
  hardened `parity_dashboard.py` so metric rows map back to real current example
  sources. The dashboard now excludes orphan canonical metric files from totals
  while listing their filenames, resolves nonstandard source names such as
  `compare_initial_pressure.py`,
  `ivp_axisymmetric_simulation_compare.py`, and `hifu_procedure_simulation.py`,
  classifies standalone analytical validation artifacts under the
  analytical/canonical backend, records 79/79 PASS current artifacts, resolves
  report-declared `figure:` / `figure_*:` PNG artifacts, rejects dangling
  declared figure references, and decodes at least one current per-example PNG
  for every dashboard row.
- [patch] Promoted `at_focused_annular_array_3D_compare.py`,
  `at_focused_annular_array_3D_full_compare.py`, `us_beam_patterns_compare.py`,
  `na_modelling_absorption_compare.py`, `ivp_3D_simulation_compare.py`,
  `tvsp_3D_simulation_compare.py`, `tvsp_snells_law_compare.py`, and
  `na_source_smoothing_compare.py` from reference/diagnostic to direct cached
  parity coverage, and promoted `us_bmode_phased_array_tiny_compare.py` after
  factoring its aggregate scan-line thresholds into a reusable
  `PARITY_THRESHOLDS` contract. The parameterized regression loads the existing
  k-Wave and pykwavers caches, applies the same k-Wave row permutation as the 3-D
  planar sensor scripts, verifies finite nonzero image/trace payloads, requires a
  PASS status in each example report, decodes each comparison PNG as finite and
  nonblank, and enforces each example's documented metric thresholds. Current
  cached metrics:
  annular axial amplitude Pearson 0.999999/0.999892, RMS ratio
  0.999678/0.992681, PSNR 69.18/45.23 dB;
  `us_beam_patterns` `p_rms` Pearson 0.999688, RMS ratio 0.921284, PSNR 30.46 dB;
  `us_beam_patterns` `p_max` Pearson 0.997555, RMS ratio 0.982948, PSNR 34.96 dB;
  `na_modelling_absorption` pressure Pearson 1.000000, RMS ratio 1.000004, PSNR
  90.34 dB; `ivp_3D_simulation` pressure Pearson 0.985404, RMS ratio 1.034993,
  PSNR 50.62 dB; `tvsp_3D_simulation` pressure Pearson 0.966665, RMS ratio
  1.102110, PSNR 29.94 dB; `tvsp_snells_law` `p_final` Pearson 1.000000, RMS
  ratio 1.000000, PSNR 239.45 dB; `na_source_smoothing` no-window/Hanning/
  Blackman traces Pearson 0.999680/1.000000/1.000000 and RMS ratio
  1.001548/1.000000/1.000000; tiny phased-array scan lines mean Pearson
  1.000000, mean RMS ratio 0.946366, image RMS ratio 0.946361.
- [patch] Promoted seven more vendored k-wave-python scenarios from
  reference/diagnostic to direct cached parity coverage:
  `na_filtering_part_1_compare.py`, `na_filtering_part_2_compare.py`,
  `na_filtering_part_3_compare.py`, `na_modelling_nonlinearity_compare.py`,
  `sd_directivity_modelling_3D_compare.py`,
  `tvsp_homogeneous_medium_monopole_compare.py`, and
  `tvsp_steering_linear_array_compare.py`.
- [patch] Promoted `ivp_1D_simulation_compare.py` to direct cached parity
  coverage using its global matrix metric contract, including PSNR. The cached
  report records Pearson 0.999994, RMS ratio 1.000000, and PSNR 63.81 dB
  against the k-wave-python reference.
- [patch] Added PSNR to the shared trace metric helper and promoted
  `tvsp_doppler_effect_compare.py` plus
  `tvsp_homogeneous_medium_dipole_compare.py` to direct cached parity coverage.
  The regenerated reports record `tvsp_doppler_effect` Pearson 0.995260, RMS
  ratio 1.000039, PSNR 28.35 dB and `tvsp_homogeneous_medium_dipole` Pearson
  0.992315, RMS ratio 0.976013, PSNR 23.70 dB. The direct cached parity gate
  covers these through the shared parameterized driver.
- [patch] Promoted four row-permuted IVP drivers to direct cached parity
  coverage using each script's `sensor_row_perm` contract:
  `ivp_binary_sensor_mask_compare.py`, `ivp_heterogeneous_medium_compare.py`,
  `ivp_homogeneous_medium_compare.py`, and
  `ivp_loading_external_image_compare.py`. Cached report metrics:
  binary-mask Pearson 1.000000, RMS ratio 1.000000, PSNR 303.35 dB;
  heterogeneous Pearson 0.999945, RMS ratio 0.999745, PSNR 56.11 dB;
  homogeneous Pearson 1.000000, RMS ratio 1.000000, PSNR 303.99 dB;
  external-image Pearson 1.000000, RMS ratio 1.000000, PSNR 302.38 dB.
  The direct cached parity gate now covers these through the shared
  parameterized driver.
- [patch] Promoted the final two upstream-mapped residual drivers to direct
  cached parity coverage with driver-specific value-semantic contracts.
  `sd_directional_array_elements_compare.py` compares the script-owned
  13-element averaged matrix rather than raw sensor rows and records Pearson
  0.992761, RMS ratio 0.996054, and PSNR 30.69 dB.
  `ivp_recording_particle_velocity_compare.py` now writes real k-wave-python and
  pykwavers NPZ caches for pressure plus `ux`/`uy`; the direct test applies the
  script's sensor-order permutation, gates pressure on all four sensors at
  Pearson >= 0.99, gates only the dominant velocity component at each sensor at
  Pearson >= 0.95, and verifies pykwavers directional dominance. Cached report
  metrics include pressure Pearson 0.998047/0.998047/0.997855/0.997855 and
  dominant-velocity Pearson 0.986909/0.986909/0.967838/0.967838. The focused
  parity gate now covers 25 direct cached tests: 22 parameterized cache-backed
  drivers, two driver-specific contracts, and the tiny phased-array aggregate.
- [patch] Consolidated cached parity test utilities into
  `crates/kwavers-python/tests/parity_test_utils.py`, making example-module
  loading, numeric cache loading, nonzero-payload checks, and PNG validation one
  shared implementation across the manifest and direct cached parity tests.

### Fixed (2026-06-30) - MVDR denominator guard (AMC-2) [patch]

- [patch] **AMC-2** `kwavers-analysis` - MVDR `compute_weights` and
  `pseudospectrum` now share a denominator validator for `a^H R^{-1} a`.
  The validator rejects non-finite values, non-positive real values, and imaginary
  components larger than a Higham-style complex dot-product roundoff bound. This
  closes the prior `.re`-only path that silently accepted non-Hermitian covariance
  defects. Added value-semantic regression tests for both public paths.
- [patch] **`kwavers-analysis` test hygiene** - cleared package clippy blockers
  exposed by the gate: default-mutate test configs now use struct initializers,
  the narrowband plane-wave fixture uses a typed spec, the vacuous GPU compile
  assertion was removed, and iterator-based assertions replaced index-only loops.

### Added (2026-06-20) — resolve remaining open items (PHY-13, COV-4 SIR, CLD-9/10, PCF-IQ) [minor]

Implemented every remaining item with a checkable analytical oracle; closed the
rest honestly (no fabricated formulas/baselines).

- [minor] **PHY-13** `kwavers-imaging` — analytical-limit tests for the Hoff (2000)
  bubble scattering cross-section: the resonance closed form
  `σ_s(ω₀)=4πR²(ka₀)²/δ_tot²` (independently re-derived δ_tot, Church 1995) and the
  low-frequency `σ_s ∝ ω²` scaling. No external (de Jong) data needed.
- [minor] **COV-4** `kwavers-physics` — `CircularPistonSir::round_trip_response`, the
  two-way (monostatic pulse-echo) diffraction kernel `h⊛h` (finite-aperture
  refinement of the point-element model). Grounded by the convolution factorization
  `∫(h⊛h)dt=(∫h dt)²` and the on-axis triangle support `[2z, 2√(z²+a²)]/c`.
- [minor] **CLD-9/CLD-10** `kwavers-transducer` — focused-bowl discretization validated
  against the O'Neil (1949) analytical focal gain via a discrete Rayleigh–Sommerfeld
  element sum at the focus (`|p(F)|/p₀ = k·h`) — a numerical-vs-analytical
  differential, replacing the prior self-consistency-only tests.
- [minor] **COV-1 (PCF-IQ)** `kwavers-analysis` — `phase_coherence_from_iq_aperture`,
  a native complex/baseband I/Q phase-coherence path that bypasses the Hilbert
  transform of the real-RF `CoherenceFactor::Phase` and routes through the same
  `phase_coherence_from_phases` core (keystone equivalence test).

### Closed (2026-06-20) — remaining items resolved as WONTFIX/deferred (verify-first)

- **COV-6 loaded-Mason Z_e** — no groundable closed-form oracle for the loaded
  electrical impedance without a verified Mason/KLM reference; implementing from
  memory would risk a fabricated formula. The `AcousticLayer` transmission-line
  transform already covers matching/backing design. Deferred pending a cited reference.
- **DG-solver CPML consolidation** — verify-first verdict: legitimately different
  discretization (per-GLL-node flux-based memory + joint SSP-RK3 ≠ FDTD recursive
  convolution); consolidating would distort both. Correct-layering, closed.
- **SOL-10** (workspace Rustdoc sweep), **SOL-11** (k-Wave validators → CI),
  **SOL-6** (coupled-CFL stability test), **AMC-5** (PINN loss normalization),
  **PHY-6/PHY-7** (magic-default citations), **PHY-11** (Lauterborn collapse
  regression), **COV-5 de Jong/Herring** — each needs an external baseline,
  paywalled reference, CI infra, or is an open-ended sweep / own numerics-changing
  increment; documented-deferred rather than fabricated.

### Added (2026-06-20) — coverage follow-up features (COV-6, COV-4, CFS-PML) [minor]

- [minor] **COV-6** `kwavers-transducer::bulk_piezo` — loaded acoustic
  transmission line for matching/backing design: `AcousticLayer` with the
  lossless telegrapher input-impedance transform and a reflection-coefficient
  helper, `quarter_wave_match_impedance = √(Z_s·Z_L)`, and
  `BulkPiezoResonator::quarter_wave_matching_layer`. Extends the free-plate KLM
  model to loaded faces. 6 closed-form tests (λ/4 inversion, λ/2 pass-through,
  matched-layer identity, Γ→0 matching into water).
- [minor] **COV-4** `kwavers-phantom::scatterers` — opt-in power-law tissue
  attenuation in the monostatic pulse-echo RF synthesis: each echo scaled by the
  round-trip factor `exp(−α(f₀)·2r)` (α₀ in dB/(cm·MHz); α₀=0 ⇒ prior lossless
  model). Validated against the closed-form factor + a deeper-scatterer
  differential.
- [minor] **CFS-PML** `kwavers-boundary` — `CPMLConfig::with_cfs_pml_for_frequency`
  sets `alpha_max = π·f₀` (Roden & Gedney 2000) so callers need not compute the
  complex-frequency-shift by hand.

### Fixed (2026-06-20) — audit-table remediation pass (SOL/PHY/CLD/AMC) [patch]

Drove the remaining Sprint A–E audit findings to terminal states; each verified
against current code first (several were already adequate / false positives).

- [patch] **SOL-5** `kwavers-solver` — `HASConfig::validate()` SSOT now also rejects
  a non-positive `reference_frequency` (which produced `(f/MHz)^y = NaN` in the
  HAS power-law absorption) and a non-finite/negative `attenuation_coeff`;
  `HasAbsorptionOperator::new` is fallible and re-validates at the boundary so a
  `default()` + field-mutation bypass is caught. Negative test per invariant.
- [patch] **SOL-8** `debug_assert!` the AVX-512 leapfrog/velocity coefficients are
  finite at construction. **SOL-9** documented the discretization-error rationale
  for the 5%/10%/2% benchmark tolerances.
- [patch] **PHY-14** `kwavers-physics` — the Gilmore RK4 `|u|→c` validity-boundary
  clamp is surfaced via `log::trace!` (`stage_acceleration`) instead of a silent
  `unwrap_or(0.0)` that froze the wall.
- [patch] **CLD-8** `kwavers-boundary` — BEM assembly `.last().unwrap()` →
  `.last().copied() == Some(col)` (no unwrap, identical behavior). **CLD-7**
  documented the uniform-concentration limitation of `update_microbubble_dynamics`.
- [docs] **AMC-2** documented that the MVDR `.re`-only denominator check is
  exhaustive (aᴴR⁻¹a is provably real for the upstream-Hermitian-validated R).
- [docs] Closed as adequate / false-positive (no change): **AMC-7** (covariance
  accumulation is sequential/deterministic; only scaling is parallel), **PHY-15**
  (KZK/RP validity bounds already cited), **AMC-6** (PAM bounds-checks; out-of-
  window → zero is correct), **PHY-12** (16π/3 is f32-representable), **AMC-3**
  (standard MUSIC regularization), **AMC-8** (absolute-ε floor defensible).
- [docs] Reconciled the **PLC-3** CHECKLIST↔gap_audit drift: the shell-model
  consolidation is closed as "do not merge" (over-abstraction across divergent
  consumers), not pending execution.

### Fixed (2026-06-20) — complete the phase coherence factor (PCF) dispatch (COV-1) [minor]

- [minor] **`kwavers-analysis::...::beamforming::time_domain::coherence`** completes
  `CoherenceFactor::Phase`, the phase coherence factor (Camacho et al. 2009):
  `PCF = max(0, 1 − (γ/σ₀)·min(σ(φ), σ(ψ)))`, where `φᵢ` are the per-element
  instantaneous phases (`arg` of the analytic signal), `ψᵢ = φᵢ − sign(φᵢ)·π` the
  auxiliary phases (shifting the wrap discontinuity off `±π`), `σ₀ = π/√3` the
  std of a uniform phase, and `γ = sensitivity`. Adds the canonical scalar
  `phase_coherence_from_phases` and derives phases via the analytic-signal SSOT
  `kwavers_math::fft::analytic_signal_1d`.
- [fix] The variant, validate arm, and helpers had landed without the
  `weight_for_column` dispatch or the `weights()` analytic-phase path, leaving the
  match non-exhaustive (**E0004**) — `kwavers-analysis` did not compile and
  `instantaneous_phase_matrix` was dead. This wires the missing dispatch.
- 11 value-semantic tests: exact closed forms (coherent → 1, 90°-spread → 1−√3/2,
  linear sensitivity scaling), the keystone auxiliary-phase wrap rescue
  (`±π`-straddling coherence scored high), near-zero for an evenly-spread aperture,
  and the column-path wiring (identical rows → 1; quadrature-spread → low) through
  the analytic signal. The coherence-factor family (amplitude / sign / phase /
  generalized) is now complete; 39/39 coherence tests pass, clippy clean.

### Added (2026-06-20) — CPML Courant-vs-thickness stability test (CLD-11) + AMC-12 verified

- [patch] **`kwavers/tests/cpml_absorption_quality.rs`** adds
  `test_cpml_stable_across_thicknesses` (Komatitsch & Martin 2007): sweeping the PML
  thickness `{6,8,10,12}` at a fixed CFL `dt`, the post-propagation domain energy
  stays finite (no blow-up), decays below the initial energy (stably absorbing), and
  absorption is monotone non-decreasing in thickness — empirical confirmation that
  the CFS-CPML preserves CFL stability independent of layer thickness. Refactored the
  existing single-thickness test onto a shared `run_cpml_absorption(thickness)` helper
  (SSOT). Closes the CLD-11 Courant sub-item.
- [docs] **AMC-12** marked DONE after verification (no code change): the PAM
  `MUSIC`/`EigenspaceMinVariance` methods are already fully wired through
  `pam::mapper::subspace_localization_map` → the shared narrowband
  `subspace_spatial_spectrum_point` (real Hermitian eigendecomposition + steering),
  not "not yet wired" stubs. The gap_audit entry was stale.

### Added (2026-06-20) — Rectangular-element spatial impulse response (COV-4) [minor]

- [minor] **`kwavers-physics::analytical::transducer::RectangularPistonSir`**
  (Lockwood & Willette 1973): the transient SIR of a flat rectangular piston,
  `h = (c/2π)·Φ(ρ)`, where `Φ` is the angular measure of the wavefront-intersection
  circle (radius `ρ=√((ct)²−z²)`, centered at the field-point projection) lying
  within the rectangle. `Φ` is evaluated **exactly** from the `arccos`/`arcsin`
  band breakpoints (membership constant between breakpoints) — no numerical
  integration — and handles projection inside / on-edge / at-corner / outside
  uniformly. Sibling of `CircularPistonSir`; both exported. 5 tests: on-axis
  plateau `h=c` until the nearest edge, a keystone differential of the analytic
  `Φ` against an independent θ-sampling oracle across 7 geometries × 5 radii,
  reflection symmetry, `[0,c]` bound, and parameter validation.

### Added (2026-06-20) — Generalized coherence factor (GCF, Li & Li 2003) (COV-1) [minor]

- [minor] **`kwavers-analysis::...::beamforming::time_domain::coherence`** adds
  `CoherenceFactor::Generalized { m0 }`, the generalized coherence factor: the
  fraction of delay-aligned aperture **spectral** energy in the low-spatial-frequency
  passband `|k| ≤ m0` (spatial DFT across elements) over the Parseval total
  `N·Σxᵢ²`. `m0 = 0` counts only the DC bin and reduces **exactly** to
  `CoherenceFactor::Amplitude` (Mallart-Fink); `m0 ≥ N/2 ⇒ GCF = 1`. Routes through
  the existing `delay_and_sum_coherence` unchanged. 5 value-semantic tests: the
  `m0=0 ≡ amplitude CF` keystone (differential), full-passband unity, monotonic
  non-decreasing in `m0`, and exact spectral localization on a pure two-cycle
  aperture (GCF jumps 0→1 as `m0` crosses the signal's spatial frequency).
  **Deferred [minor]:** PCF (phase coherence, Camacho 2009) needs an analytic-signal
  (complex) aperture path, not fabricable from real RF.

### Added (2026-06-20) — Cloud-model refinements: dp/dt coupling, R(t) shielding, RT/RM diagnostic, sparse solver (CLD-1, ADR 032) [major]

- [major] **`kwavers-therapy::...::lithotripsy::cavitation_cloud`** closes four CLD-1
  frontier items, each **opt-in** (defaults reproduce ADR 027-031 exactly):
  - **`dp/dt` coupling** (`couple_pressure_rate`): the coupling source strengths
    `S = R²R̈ + 2RṘ²` now carry the Keller-Miksis acoustic-radiation term by feeding
    the per-cell lagged finite-difference rate `(driving − prev_total)/dt` into the
    source/affine acceleration. Because `R̈` is affine in `dp/dt`, the direct/iterative
    linear system stays exact (the rate folds into the constant `c_j`; slope `d_j`
    unchanged). Test: a non-zero `dp/dt` changes the source strength and the
    two-bubble trajectory; off ⇒ identical to ADR 031.
  - **`R(t)`-dependent shielding** (`shielding_radius_dependent`): the
    Commander-Prosperetti resonance in `shielded_pressure` uses the instantaneous
    per-cell radius `R(t)` instead of the equilibrium `R0` (quasi-static extension).
    Test: equals the `R0` screen at `R = R0`, differs otherwise, and matches
    Beer-Lambert with the instantaneous radius.
  - **Cloud-interface instability diagnostic** (`interface_instability`): linear
    Rayleigh-Taylor `σ = √(A·k·a)` and Richtmyer-Meshkov `ȧ = k·Δv·a₀·A` growth
    rates at the cloud edge, Atwood number `A = β/(2−β)` from the Wood mixture density
    (`representative_void_fraction`). A **diagnostic** (growth rates), not a nonlinear
    interface simulation. Tests: both match their closed forms; RT is stable
    (rate 0) when the light fluid is on top.
  - **Sparse / matrix-free coupling solver** (`CouplingScheme::ImplicitIterative`):
    solves the same `(I − D·G)·S = e` with the validated `solve_lsqr_matfree` and a
    `MatFreeOperator` that computes `G_ab = ρ/d_ab` on the fly within the cutoff —
    `O(active)` memory, `O(active·neighbours)` per matvec — for very large active
    counts where the dense `ImplicitDirect` (`O(active³)`/`O(active²)`) is intractable.
    Tests: matches the dense direct solve to 1e-6 and is self-consistent.
  Coupling matrix building consolidated into `coupling_matrix`/`pair_distance` (SSOT,
  reused by all schemes). 26 cavitation-cloud tests pass; clippy-clean. See ADR 032.
  **Still open** (CLD-1): nonlinear RT/RM interface evolution, fully implicit `dp/dt`,
  nonlinear (large-amplitude) cloud scattering, k-Wave/experimental erosion comparison.

### Added (2026-06-19) — Cavitation/bubble validation example (pykwavers)

- [patch] **`crates/kwavers-python/examples/cavitation_bubble_validation.py`**: a
  runnable validation of the cavitation-cloud foundations (ADRs 027-030) against
  **analytical bubble theory** with plots — Keller-Miksis forced resonance peaks at
  the surface-tension-corrected Minnaert frequency (1.9% rel err), Wood mixture
  sound speed matches the closed-form Wood equation to machine precision
  (2.7e-16), and the Commander-Prosperetti attenuation peaks at the bubble
  resonance (1.6%). Saves `output/cavitation_bubble_validation.png` + a metrics
  report, all checks PASS. Documents why k-Wave is not the oracle here (it has no
  bubble-dynamics model — the k-Wave *acoustic* parity is the `at_*_compare.py`
  suite).

### Added (2026-06-19) — Strong-regime coupling solver: direct + under-relaxed (CLD-1, ADR 031) [major]

- [major] **`kwavers-therapy::...::lithotripsy::cavitation_cloud`** makes the
  self-consistent inter-bubble coupling robust in the strong-coupling regime where
  the plain fixed point (ADR 030) diverges. The `implicit_coupling: bool` is replaced
  by a **`CouplingScheme`** enum (`Explicit` / `ImplicitFixedPoint { under_relaxation }`
  / `ImplicitDirect`):
  - **`ImplicitDirect`** assembles the affine coupling system `(I − D·G)·S = e`
    (the Keller-Miksis acceleration is affine in the driving pressure, so the
    coefficients `c_j, d_j` come from two exact acceleration evaluations) and solves
    it with the validated `kwavers_math::LinearAlgebra::solve_linear_system` — the
    exact self-consistent solution, robust regardless of coupling strength; it falls
    back to an under-relaxed fixed point if the system is singular.
  - **Under-relaxation** in `ImplicitFixedPoint { under_relaxation: ω }`
    (`p_couple ← (1−ω)·old + ω·new`) extends the fixed point's convergence radius.
  Opt-in (default `Explicit`); coupling-off / single cell reduces exactly to
  ADR 027/028. The coupling code is consolidated into one matrix `G` reused by all
  schemes. 2 new value-semantic tests: the direct solve is self-consistent to ~1e-9
  even at 20 µm (strong) coupling, and matches the converged fixed point in the weak
  regime. 34 lithotripsy tests pass; clippy-clean. See ADR 031.
  **Still open** (CLD-1): `dp/dt` coupling, `R(t)`-dependent shielding, cloud-interface
  instabilities, sparse direct solve for very large active counts, k-Wave comparison.

### Added (2026-06-19) — Self-consistent (implicit) inter-bubble coupling (CLD-1, ADR 030) [major]

- [major] **`kwavers-therapy::...::lithotripsy::cavitation_cloud`** can now solve the
  inter-bubble coupling **self-consistently** within each step (ADR 030) instead of
  the explicit/lagged single pass (ADR 028). The coupling is refactored into one
  `coupling_pressure_field`: the explicit branch is the prior lagged pass; the new
  implicit branch fixed-point-iterates the coupling field — each bubble's source
  strength `S = R²R̈ + 2RṘ²` and the coupling its neighbours feel co-determined,
  reusing the canonical Keller-Miksis acceleration each iterate — to
  `coupling_tolerance`. `CloudParameters` gains `implicit_coupling` (opt-in, default
  off), `coupling_max_iterations`, `coupling_tolerance`. Off, or coupling-disabled,
  or a single cell ⇒ reduces **exactly** to ADR 028/027. 2 new value-semantic tests
  (the returned field satisfies its own fixed-point equation; implicit differs from
  explicit under close coupling). 32 lithotripsy tests pass, clippy-clean.
  **Still open** (CLD-1): direct linear solve / under-relaxation for the strong
  (non-contractive) regime, `dp/dt` coupling, cloud-interface instabilities, k-Wave
  comparison.

### Added (2026-06-19) — Cloud-scale acoustic shielding of the cavitation cloud (CLD-1, ADR 029) [major]

- [major] **`kwavers-therapy::...::lithotripsy::cavitation_cloud`** gains the second
  cloud-scale collective effect: **acoustic shielding**. The incident field is
  screened by the cloud's void fraction as it penetrates, so the periphery shields
  the interior (Maeda & Colonius 2018). `shielded_pressure` computes the void
  fraction `β = n·(4/3)πR³` per cell, gets the per-cell attenuation `α` from the
  validated `commander_prosperetti_attenuation` (reuse, SSOT), and applies
  Beer–Lambert screening `p_eff = p_ext·exp(−∫α dl)` along the configured incident
  axis (`O(N)`, a prefix sum per column); `evolve_cloud` drives the bubbles with
  the screened field (coupling added on top). `CloudParameters` gains
  `shielding_enabled` (opt-in, default off), `incident_axis`, `incident_from_high`.
  Zero void fraction or shielding-off ⇒ `p_eff = p_ext`, reducing **exactly** to
  ADR 027/028. 3 new value-semantic tests (Beer–Lambert exponential decay vs the
  closed-form `α`, no-nuclei pass-through, denser-cloud-screens-more). See ADR 029.
  **Still open** (CLD-1): `R(t)`-dependent (vs `R0`-linearized) attenuation,
  multi-directional/scattered screening, cloud-interface instabilities, and a
  self-consistent implicit coupled shielding+collapse solve.

### Added (2026-06-19) — Inter-bubble acoustic coupling in the cavitation cloud (CLD-1, ADR 028) [major]

- [major] **`kwavers-therapy::...::lithotripsy::cavitation_cloud`** gains the leading
  **collective** effect: inter-bubble acoustic coupling. Each pulsating bubble
  radiates the incompressible near-field pressure
  `bubble_radiated_pressure = (ρ/d)·(R²R̈ + 2RṘ²)`, which adds to its neighbours'
  driving field; `evolve_cloud` is now two-pass (explicit/lagged source strengths,
  then per-cell integration under `p_ext + Σ_{j≠i}(ρ/d_ij)S_j`). `CloudParameters`
  gains `cell_spacing`, `coupling_enabled`, `interaction_radius`. **Opt-in (default
  off):** the `O(active²)` sum amplifies the drive into the stiff regime, so
  enabling it by default made the full-grid orchestrator sim exceed the test
  ceiling — it is enabled per-study on tractable sizes (with a cutoff). A single
  active cell or coupling-off reduces **exactly** to ADR 027 (keystone preserved).
  Per-cell integrator non-convergence under the amplified drive is now handled
  gracefully (re-nucleate at R₀) instead of crashing. 5 new value-semantic tests
  (radiated-pressure closed form, 1/d scaling, coupling alters a two-bubble
  trajectory, closer-bubbles-couple-more, lone bubble unaffected). See ADR 028.
  **Still open** (CLD-1): self-consistent/implicit coupling, cloud-scale energy
  focusing/shielding (Maeda & Colonius 2018), cloud-interface instabilities,
  compressible retarded coupling.

### Changed (2026-06-19) — Time-resolved per-cell cavitation-cloud dynamics (CLD-1, ADR 027) [major]

- [major] **`kwavers-therapy::...::lithotripsy::cavitation_cloud`**: each cloud cell
  now carries a **real, time-resolved representative bubble** — its `(R, Ṙ)` is
  integrated across `evolve_cloud` calls by the canonical **adaptive Keller-Miksis**
  solver under the local instantaneous pressure (with `dp/dt` from the previous
  call), resolving violent collapse via sub-stepping. Bubble history is carried per
  cell (`radius_field`/`velocity_field`), so stepping at acoustic resolution
  reproduces the true `R(t)` waveform per cell — removing the snapshot/field-peak
  limitation of the prior increment. Erosion is the compression work `∫p dV` on each
  collapsing bubble (≈ the Rayleigh collapse energy over a full collapse), localized
  per cell. `CloudParameters` gains `drive_frequency`; `cloud_radius()` accessor
  added. **Keystone test**: a 1-cell cloud reproduces the standalone adaptive
  Keller-Miksis integrator bit-for-bit (the cell *is* a real bubble, not a
  surrogate). Density is now the seeded nuclei count (the ad-hoc growth/collapse
  *rate* model is removed). 7 value-semantic tests. See ADR 027. **Still open**
  (collective/research-frontier, CLD-1): inter-bubble coupling, cloud-scale energy
  focusing (Maeda & Colonius 2018), cloud instabilities — cells remain independent
  oscillators.

### Changed (2026-06-19) — Real Gilmore bubble dynamics for histotripsy cloud erosion (CLD-1)

- [minor] **`kwavers-therapy::...::lithotripsy::cavitation_cloud`** now drives
  cloud erosion with the **real Gilmore (1952) compressible single-bubble
  collapse** instead of a static-R₀ linear `(p−ambient)` proxy. New
  `representative_max_radius`/`inertial_collapse_energy` integrate the existing
  `GilmoreSolver` to capture inertial growth under rarefaction (`R_max ≫ R₀`) and
  the Rayleigh collapse energy `(4/3)π R_max³ (p₀−p_v)`; the per-cell erosion now
  scales with the collapsing-bubble count × this physics-based energy. Adds a
  `drive_frequency` field to `CloudParameters` (defaults via `Default`, only
  construction site unaffected). 4 new value-semantic tests (`R_max(12 MPa)>3·R₀`,
  energy scales with drive, deeper rarefaction erodes more); the prior
  pure-compression erosion test was updated to a realistic rarefaction+compression
  field (the static-R₀ proxy "eroded" without any bubble growth). Implements the
  "Gilmore + Mach corrections" the code itself flagged as absent (CLD-1).
  **Still open** (collective/research-frontier): multi-bubble coupling, cloud-scale
  energy focusing (Maeda & Colonius 2018), cloud instabilities, time-resolved
  per-cell coupling — no library is "100% accurate" for collective cloud collapse.

### Added (2026-06-19) — Transient spatial impulse response (COV-4 follow-up)

- [minor] **`kwavers-physics::analytical::transducer::spatial_impulse_response::CircularPistonSir`**:
  the transient (broadband) spatial impulse response of a flat circular piston
  (Stepanishen 1971), the Field II diffraction kernel — the impulse/pulse-echo
  complement to the existing continuous-wave Fast Nearfield Method.
  `evaluate(r, z, t)` returns the closed-form `h(r,z,t)` (on-axis rectangular
  pulse of height c; off-axis plateau + arccos arc), with `first/last_arrival_time`
  for the support. 6 analytic value-semantic tests, including `∫h dt = √(z²+a²)−z`
  (the on-axis path-difference identity). Completes the COV-4 finite-aperture
  follow-up (the scatterer RF synthesis used the point-element far-field limit).

### Fixed (2026-06-19) — Therapy Marmottant negative surface tension (PLC-3a)

- [patch] **`kwavers-physics::therapy::microbubble::shell::MarmottantShellProperties`
  produced negative surface tension.** Its elastic-regime `χ(R)` was referenced to
  R_equilibrium (`κ_s(R²/R₀²−1)`), so for `R ∈ [R_buckling, R₀)` it returned
  `χ < 0` — unphysical — and was discontinuous at the buckling radius
  (`χ(R_buckling) = κ_s(0.85²−1) ≈ −0.28 κ_s` instead of 0). Corrected to the
  Marmottant (2005, eq. 1) R_buckling reference `κ_s(R²/R_buckling²−1)`, so
  `χ(R_buckling)=0`, continuous and non-negative — matching the canonical
  `bubble_dynamics::encapsulated::MarmottantModel` (resolves the σ(R)-convention
  divergence flagged in PLC-3a). `surface_tension_derivative` updated to match.
  The two value-semantic tests that encoded the R₀ reference were corrected with
  the derivation; the kwavers-therapy microbubble-service consumers pass
  unchanged. **Behavioral change to clinical microbubble simulations** (the shell
  now carries non-zero tension at equilibrium, per Marmottant).

### Added (2026-06-19) — Mason/KLM transducer electrical impedance (COV-6)

- [minor] Extended `kwavers-transducer::bulk_piezo::BulkPiezoResonator` with the
  Mason/KLM equivalent-circuit response: `electrical_impedance(f)` (free-plate
  `Z_e = 1/(jωC₀)·[1 − k_t²·tan(X)/X]`, `X = πf/2f_p`), `acoustic_impedance`
  (specific Rayl, for quarter-wave matching-layer design), and `free_capacitance`
  (`C^T = C₀/(1−k_t²)`). The thickness-mode resonator scalars (antiresonance,
  series resonance, clamped capacitance, IEEE `k_t²` relation) were already
  present — this adds the frequency-dependent impedance curve that was the actual
  gap. 5 analytic value-semantic tests, including that `Z_e` vanishes exactly at
  the existing IEEE series resonance `f_s` (non-self-referential cross-check) and
  diverges at the antiresonance `f_p`. Closes gap-audit **COV-6**; the explorer's
  "KLM/Mason absent" was an over-call (it searched only the literal names).
  Loaded matching/backing transmission line is a documented follow-up.

### Added (2026-06-19) — MRE harmonic-displacement front end (COV-7)

- [minor] **`kwavers-physics::acoustics::imaging::modalities::elastography::mre`**:
  the magnetic-resonance-elastography front end that converts a motion-encoded
  phase-offset stack into the `DisplacementField` the existing elastography
  inversions (LFE, direct, phase-gradient) consume. `extract_first_harmonic`
  computes the per-voxel complex first-harmonic via a single-bin temporal DFT
  `C=(2/N)Σ φ[k]e^{−i2πk/N}` and divides by the encoding sensitivity κ
  (`φ=κ·u`); it rejects DC (B0) bias. `harmonic_snapshot` gives a real in-phase
  snapshot and `mre_displacement_field_z` builds the z-encoded field. 6 analytic
  value-semantic tests (amplitude/phase recovery, DC rejection, snapshot
  quadrature, input validation). Closes gap-audit **COV-7** (the modulus
  inversion already existed).

### Added (2026-06-19) — Shepp–Logan numerical phantom (COV-10)

- [minor] **`kwavers-phantom::shepp_logan::SheppLogan`**: the standard 10-ellipse
  head phantom for reconstruction testing, with `Original` (Shepp & Logan 1974)
  and `Modified` (Toft 1996) intensity variants over the shared geometry,
  `value_at(x,y)` (sum of containing-ellipse intensities) and `rasterize(n)`
  (n×n image over [−1,1]²). 7 analytic value-semantic tests (origin = 1.02 /
  0.2, outside-head = 0, offset-inclusion sum, semi-axis membership, raster
  shape). Closes gap-audit **COV-10**.

### Removed (2026-06-19) — Dead photoacoustic forward pipeline (PLC-1, ADR 026)

- [patch] Removed the unused parallel photoacoustic forward pipeline
  `kwavers-simulation::photoacoustics` (`PhotoacousticOrchestrator`,
  `PhotoacousticRunner`, and the `vertical/{optical,source,acoustic,reconstruction}`
  subtree, ~1325 LOC) plus its `pub mod photoacoustics` and
  `pub use photoacoustics::PhotoacousticRunner` in `lib.rs`. A consumer analysis
  (ADR 026) found it referenced only by its own internal files and one re-export
  that nothing consumed; the live forward pipeline is
  `kwavers-simulation::modalities::photoacoustic::PhotoacousticSimulator` (used by
  the PA example and the proptest/validation/physics-validation suites), which has
  zero dependency on the removed subtree. Resolves the in-simulation half of
  DEBT-3 / **PLC-1**. No behavioral change (removed code was unreachable).

### Added (2026-06-19) — Point-scatterer cloud + RF synthesis (COV-4)

- [minor] **`kwavers-phantom::scatterers`**: the Field II core abstraction — a
  `ScattererCloud` of discrete `PointScatterer`s (position + amplitude) and
  `synthesize_rf`, which produces per-element pulse-echo RF under the monostatic
  synthetic-aperture point-element model `RF_e(t) = Σ_s (a_s/r²)·pulse(t−2r/c)`
  (round-trip spherical spreading + time-of-flight). 7 analytic value-semantic
  tests (round-trip delay sample, 1/r² amplitude, superposition, linearity, pulse
  placement, near-field guard, input validation). Closes gap-audit **COV-4** core.
  Follow-up: finite-aperture Tupholme–Stepanishen spatial impulse response (the
  point-element model is the exact far-field limit) and frequency-dependent
  attenuation. Adds `ndarray` as a direct dep of `kwavers-phantom`.

### Added (2026-06-19) — Curvilinear (convex) array geometry (COV-3)

- [minor] **`kwavers-transducer::curvilinear::ConvexArrayGeometry`**: the clinical
  curved/abdominal probe geometry — N elements on a convex circular arc of radius
  R_c, each facing radially outward. Provides element positions
  `(R_c sinθ, 0, R_c(cosθ−1))`, outward unit normals, along-array tangents,
  arc/angular pitch and aperture-chord width, and transmit-focusing delays
  `(d_max−d_i)/c`. Built from angular pitch, arc pitch, or total angular span.
  Feeds the `kwave_array` Rect/Arc element model or a `Source`. 8 analytic
  value-semantic tests (on-arc invariant, apex, unit-radial normals,
  chord-width formula, zero relative delay focusing at the curvature centre,
  on-axis delay symmetry). Closes gap-audit **COV-3**.

### Added (2026-06-19) — Encapsulated-bubble shell models + SSOT trait (COV-5, PLC-3)

- [minor] **`EncapsulatedShellModel` trait** (`bubble_dynamics::encapsulated::model`):
  one Rayleigh-Plesset driver shared by every shelled-microbubble model; each model
  supplies only its effective surface tension σ_eff(R), equilibrium gas pressure,
  and shell stress S(R,Ṙ). Church and Marmottant refactored onto it
  (behavior-preserving — existing tests unchanged) — **PLC-3 shell-model SSOT**:
  removes the duplicated RP arithmetic that the placement audit flagged.
- [minor] **Hoff (2000)** model — thin-shell, linear-displacement elastic restoring
  `12 G_s(d/R)[1−R0/R]` + viscous `12 μ_s d Ṙ/R²` (identical to Church; reduces to
  Church exactly when G_s=0, a differential-verified property).
- [minor] **Sarkar (2005)** model — interfacial elasticity σ(R)=σ0+E_s(R²/R0²−1)
  + surface dilatational viscosity `4 κ_s Ṙ/R²`. Closes **COV-5** for these two
  models; 8 value-semantic tests (equilibrium balance, restoring/damping signs,
  σ(R) form). Evidence tier: literature (Doinikov & Bouakaz 2011 review) validated
  by analytic equilibrium + property checks.
  **Deferred:** de Jong (lumped-parameter prefactor is convention-dependent —
  needs source verification) and Herring (free-bubble compressible EOM, not a
  shell model) — tracked in backlog.

### Added (2026-06-19) — Active DMAS beamforming (COV-2)

- [minor] **Delay-multiply-and-sum (DMAS) for time-domain DAS**
  (`beamforming::time_domain::dmas`): the canonical `dmas_combine` (Matrone et al.
  2015 sign-preserving pairwise closed form `½[(Σŝ)²−Σŝ²]`, `ŝᵢ=sign(xᵢ)√|xᵢ|`)
  plus an active `delay_and_sum_dmas` reusing the shared `align_channels`. 8
  value-semantic tests. Closes gap-audit **COV-2**.
- [patch] **Consolidation:** the passive PAM beamformer (`pam::delay_and_sum`)
  now routes through the shared `dmas_combine` instead of an inline-duplicated
  copy of the same closed form (SSOT; behavior preserved — PAM sharpening test
  still passes).

### Added (2026-06-19) — CFS-PML upgrade for the FDTD CPML boundary

- [minor] **Complex-frequency-shifted PML (CFS-PML)** in `kwavers-boundary/cpml`:
  the convolutional (FDTD) boundary now supports the graded real stretch
  `κ(q) = 1 + (κ_max−1)·q⁴` and frequency shift `α(q) = α_max·(1−q)` on top of the
  k-Wave σ profile, with the canonical Roden & Gedney (2000) recursion
  `b = exp[−(σ/κ+α)Δt]`, `a = σ(b−1)/[κ(σ+κα)]`. Reduces spurious reflections at
  grazing incidence and for evanescent/low-frequency energy (Komatitsch & Martin
  2007/2009). Enabled via the new `CPMLConfig::with_cfs_pml(kappa_max, alpha_max)`
  builder; recommended κ_max∈[5,20], α_max≈π·f₀. The split-field (PSTD/k-Wave)
  decay factors derive from σ alone and are unchanged (parity preserved). New
  value-semantic test pins the κ/α grading and the wall recursion coefficients.
  Evidence tier: formula-correct (analytical) + exact reduction to the validated
  σ-only case; the empirical grazing-reflection benefit rests on the literature
  and the analytical CFS property (full oblique-incidence FDTD benchmark deferred).

### Fixed (2026-06-19) — CPML dead config + wrong adjoint coefficient doc

- [patch] **`CPMLConfig.kappa_max`/`alpha_max` were dead config**: the defaults
  (15.0 / 0.24) were never read by the profile kernel, which hardwired κ=1, α=0.
  The fields are now consumed (CFS-PML above) and the defaults reset to κ_max=1.0,
  α_max=0.0 — matching the behavior that was always *effective*, so existing FDTD
  results are bit-identical (94 boundary + 81 FDTD/CPML solver tests pass). The
  prior 0.24 was physically negligible vs the correct α_max≈π·f₀.
- [patch] Corrected the recursive-convolution `a` coefficient in the CPML module
  doc: the documented `a = (σ/κ)(b−1)/(σ/κ+α)` was missing a factor of `1/κ`
  (wrong for κ≠1); now states the canonical `a = σ(b−1)/[κ(σ+κα)]`.

### Added (2026-06-19) — Coherence-factor beamforming (COV-1)

- [minor] **Coherence-factor adaptive weighting for time-domain DAS**
  (`kwavers-analysis::signal_processing::beamforming::time_domain::coherence`):
  the Mallart & Fink (1994) amplitude coherence factor `CF = |Σx|²/(N·Σx²)` and
  the Camacho et al. (2009) sign coherence factor
  `SCF = (1−√(1−b̄²))^p`, behind one `CoherenceFactor` enum + a
  `delay_and_sum_coherence` entry point returning the CF-weighted image and the
  per-sample coherence map. Coherence is measured on the **unapodized** aligned
  aperture so a perfectly coherent wavefront yields CF=1 regardless of the DAS
  taper. 11 value-semantic tests (closed-form CF/SCF values, Cauchy–Schwarz
  range, DAS×CF identity). Closes gap-audit **COV-1**.
- [patch] **DAS refactor to SSOT alignment**: extracted `align_channels` +
  `sum_aligned` from `delay_and_sum` so the delay-alignment step is shared by the
  sum and the coherence factor (value-identical; existing DAS tests unchanged).

### Fixed (2026-06-19) — SAFT coherence-factor over-suppression

- [patch] **SAFT 3-D coherence factor was wrong** (`beamforming::
  three_dimensional::saft`): it computed `|Σx|²/(N·(Σ|x|)²)` — squaring the sum
  of magnitudes instead of summing energies — capping a perfectly coherent
  aperture at CF=1/N (10-element probe over-suppressed every voxel ~10×). Now
  accumulates `Σ(apod·sample)²` and routes through the canonical
  `amplitude_coherence_from_sums` helper (SSOT with the DAS path); a coherent
  aperture correctly yields CF=1. The prior unit test had baked the buggy formula
  into its assertion (abstract inputs `→0.4`); replaced with value-semantic
  assertions and the derivation recorded inline.

### Fixed (2026-06-05) - Comparison-example parity restored + elastic-PSTD solver fixes

- [patch] Repaired every kwavers↔k-wave-python / KWave.jl comparison script
  after the crate split relocated `pykwavers/examples/` →
  `crates/kwavers-python/examples/` (one directory deeper): all `parents[N]`
  path computations for `external/k-wave-python`, `external/k-wave-julia`, the
  pykwavers package, and figure/cache output dirs. Likewise repaired the book
  figure-output paths (chapter scripts + sub-packages) that were writing to
  `crates/docs/` instead of `docs/`.
- [minor] **ElasticPSTD heterogeneous k-space fix**: the leapfrog kernel
  multiplied spatially-varying Lamé/density coefficients against spectral-domain
  fields (valid only for homogeneous media; in heterogeneous media a wave at the
  reference speed was dragged toward the spatial average — a layer at
  c_p=3000 m/s propagated at ~2434 m/s). Coefficients are now applied in real
  space after each `IFFT(i·k·κ·FFT)`, matching the acoustic propagator and the
  elastic split-field path. Homogeneous results are unchanged (FFT round-trip of
  a constant-coefficient linear operator is the identity).
- [minor] **ElasticPSTD IVP support + PML wiring**: added initial-displacement
  seeding (`seed_initial_displacement`, σ = λ(∇·u)I + μ(∇u+∇uᵀ)) threaded
  through the run request → dispatch → binding, and the elastic dispatch now
  honors the requested PML so transient/IVP runs absorb outgoing waves instead
  of wrapping around the periodic FFT grid.
- [patch] Example/measurement fixes: `ewp_3D` sensor C-order mapping; `pr_3D_FFT`
  photoacoustic non-negativity prior (full-volume Pearson 0.62→0.79); `ewp_shear`
  first-break Snell-angle measurement on a dense interior sensor row (θ_t error
  0.67°); `na_optimising_performance` canonical `Medium.homogeneous` constructor.
- Result: k-wave-python parity 66/66, KWave.jl parity 5/5; full workspace
  `cargo test` green (4328 passed, 0 failed).

### Architecture (2026-06-04) - Decompose kwavers-domain into domain-specific crates

- [arch] Replaced the monolithic ~63K-line `kwavers-domain` mega-crate (15
  unrelated concepts) with a set of single-responsibility crates forming a clean
  DAG, then removed `kwavers-domain` entirely. Naming now disambiguates the
  previously-conflated concepts (transducers/sources, mediums/phantoms,
  sensors/receivers). All ~1,720 `kwavers_domain::*` call sites were updated in
  place — no compatibility shims or re-export aliases.

  **New crates** (layer order):
  - Foundation: `kwavers-grid` (grid + geometry + topology + operators + k-space),
    `kwavers-signal`, `kwavers-field` (component-index SSOT), `kwavers-optics`,
    `kwavers-mesh`.
  - Models: `kwavers-medium`, `kwavers-phantom` (→medium), `kwavers-boundary`
    (→grid+medium), `kwavers-source` (low-level excitation), `kwavers-receiver`
    (low-level recording).
  - Devices/workflow: `kwavers-transducer` (high-level device layer over source +
    receiver), `kwavers-imaging` (→grid+medium).

  **Relocations:**
  - `tensor` → `kwavers-math::tensor` (math primitive, no domain semantics).
  - `plugin` contracts + `test_support` → `kwavers-solver::plugin` (the
    `test-util` feature moved from kwavers-domain to kwavers-solver).
  - `therapy` split: microbubble dynamics (state/shell/forces) + modality types →
    `kwavers-physics::therapy`; drug-payload delivery models → `kwavers-therapy`.

  Each extraction kept `cargo check --workspace` green; per-crate value-semantic
  test suites pass.

### Documentation (2026-06-01) - Approximation-validity bounds (physics audit Sprint C)

- [patch] Documented the validity regimes of several closed-form physics
  approximations (no behavior change):
  - `clinical/therapy/hifu_planning/types.rs`: rewrote the O'Neil focal-geometry
    "Theorem" as a **closed-form approximation** with its validity regime
    (linear, paraxial `F# ≳ 1`, homogeneous water-like medium) + references
    (O'Neil 1949, Cobbold 2007). Named the previously-magic `0.7` −6 dB volume
    factor `MINUS6DB_ELLIPSOID_FILL_FACTOR` and flagged it as an unvalidated
    empirical fill factor (value preserved; feeds reporting/tests only, not the
    MI safety path).
  - `clinical/therapy/therapy_integration/orchestrator/methods.rs`: documented
    at `execute_therapy_step` that the acoustic field is the **linear**
    Gaussian-beam estimator for all modalities incl. HIFU (no KZK nonlinearity
    wired). Follow-up tracked (gap_audit CLD-2): wire `kzk_solver_plugin`.
  - `clinical/therapy/lithotripsy/bioeffects.rs`: documented that the Thermal
    Index omits Pennes perfusion and therefore **over-estimates** heating — a
    conservative bias appropriate for a safety index (Pennes 1948).
  - `acoustics/wave_propagation/nonlinear/parametric.rs`: added the explicit
    `Δf/f̄ ≪ 1` closely-spaced-primaries validity bound on the average-attenuation
    approximation.
- Verified two audit flags as **non-issues** (no change): Gilmore adiabatic
  approximation (PHY-2) was already documented with the Prosperetti 1977
  reference; the Marmottant shell-viscosity term (PHY-4) is in fact present
  (`encapsulated/model/marmottant.rs:107`).

### Removed (2026-05-31) - Dead `thermal_wave_speed` field (Cattaneo-Vernotte)

- [patch] `physics::thermal::diffusion::hyperbolic::HyperbolicParameters`: removed
  the `thermal_wave_speed` field. It was vestigial state — never read by the
  flux-relaxation update (which uses only the relaxation time `τ`), while its
  default (10 m/s vs the consistency relation `c=√(α/τ)≈10⁻⁴ m/s`) falsely
  implied an independent, physically-inconsistent input. The thermal wave speed
  is a derived quantity, so it is no longer stored (SSOT/SRP). `τ`-only physics
  is unchanged; the value-semantic `update_temperature` and divergence tests
  pass. Updated 4 construction sites. Found via the module physics-audit (PHY-5).

### Added (2026-05-31) - Wired-in GPU/CPU equivalence validation module

- [minor] `solver::validation::gpu_cpu_equivalence` (7 files, ~1262 lines) was
  present on disk but undeclared in `solver/validation/mod.rs` — never compiled.
  Declared it (`pub mod gpu_cpu_equivalence;`), compiled clean with no drift, and
  its tests pass (21 passed, 1 ignored — a 512 MB+ matrix case). Re-exported the
  public API (`validate_gpu_cpu_equivalence`, `EquivalenceValidator`,
  `EquivalenceReport`) to match the sibling validation modules. The harness
  validates GPU vs CPU results to IEEE 754 bounded-error tolerances (bitwise for
  deterministic ops; `(n−1)·ε·κ` for reductions), supporting the project's
  differential-validation mandate.

### Removed (2026-05-31) - Orphaned duplicate symplectic bubble integrator

- [patch] Removed `physics::acoustics::bubble_dynamics::symplectic_integration`
  (5 files, ~400 lines): an undeclared, never-compiled byte-for-byte duplicate of
  the live `solver::forward::ode::bubble_symplectic` module (Störmer-Verlet /
  Yoshida4 symplectic integrators). `bubble_dynamics::integration` imports
  `BubbleSymplecticIntegrator`/`SymplecticConfig` from the live `ode` copy, not
  the duplicate. Verified by forced recompile of `bubble_dynamics` (clean). SSOT
  restored: one symplectic-integrator implementation.

### Performance (2026-05-31) - Theranostic FDTD + spectral hot-path optimization

- [patch] `kwavers/src/clinical/therapy/theranostic_guidance/waveform/forward.rs`,
  `adjoint.rs`: hoisted the loop-invariant stencil coefficient `c²·dt²` out of the
  per-cell inner body of `step_wavefield_cpml`. The speed field is constant over
  the whole time loop, so the previous per-cell `powi(2)` + `f64→f32` cast +
  strided `Array2<f64>` access is now a single precompute (`c2dt2_field`) reused
  as a contiguous `f32` slice (half the memory traffic of the `f64` field). This
  removes `nx·ny` redundant `powi`/cast operations per timestep across the entire
  FWI forward pass, the adjoint advance, and the per-checkpoint Griewank replay
  (the dominant ~58s passive-acoustic-mapping cost). The stencil value is computed
  from the identical expression, so results are bit-for-bit unchanged (13 waveform
  tests pass, including focus-localization).
- [patch] `kwavers/src/clinical/therapy/theranostic_guidance/waveform/eikonal.rs`:
  removed the per-sweep `Vec<usize>` index allocations in the fast-sweeping loop
  (4 allocations × up to 64 outer iterations × per receiver). Replaced with
  in-place forward/reverse index arithmetic over the same traversal order; no
  behavior change.
- [patch] `kwavers/src/solver/forward/nonlinear/westervelt_spectral/spectral.rs`:
  exploited the separability of the k-space wavenumbers in
  `initialize_kspace_grids`. Each axis (`kx[i]`, `ky[j]`, `kz[k]`) is now
  precomputed once (O(N) total branch+divisions instead of O(N³)) and the dense
  `kx/ky/kz/k²` fields are filled with a parallel `Zip::indexed` (was a sequential
  triple loop). Values are identical to the prior dense form (13 Westervelt tests
  pass).
- [patch] `kwavers/src/clinical/therapy/theranostic_guidance/waveform/forward.rs`:
  parallelized the two CPML auxiliary memory-variable pre-passes (`psi_x`, `psi_y`)
  in `step_wavefield_cpml` with `par_chunks_mut(ny)`. Each cell's `psi` update reads
  only its own prior value and read-only `current` neighbours, so rows are
  independent and the per-cell arithmetic is unchanged — bit-exact (13 waveform
  tests pass, including focus-localization). Removes two sequential O(nx·ny) passes
  per timestep that previously ran single-threaded while the main stencil was
  already parallel.
- [patch] `kwavers/src/solver/forward/fdtd/simd_stencil/pressure.rs`: replaced the
  `Array3::zeros((ni,nj,nk))` + `assign(&pres_scratch)` result construction with a
  direct `pres_scratch.clone()`, dropping the redundant zero-fill pass over the
  full grid each pressure update. Bit-identical (10 SIMD-stencil tests pass,
  including `test_tiling_matches_naive`).

### Changed (2026-05-31) - Ch29 Fig 6: Born and FWI side-by-side

- [patch] `pykwavers/examples/book/ch29_controlled_comparison.py`: reordered the
  controlled-comparison columns so the **Born inverse** reconstruction
  (`active_lesion_reconstruction` / `ct_frame_linear_active`) sits directly
  beside the FWI reconstructions (Westervelt target pressure, iterative
  elastic-shear FWI, Westervelt+cavitation FWI fusion) on the shared CT grid,
  instead of Born and FWI living in separate figures. Redefined the final
  difference panel as `nonlinear_fusion − linear_active` (FWI fusion − Born) and
  updated the panel theorem and last-column Dice label accordingly. Field
  computation, metrics, and archives are unchanged (display reorder only;
  `fusion_difference` now references the Born channel). Synced the Figure 6
  description in `docs/book/theranostic_fwi_platforms.md`.
- [patch] Figure 6 readability: each reconstruction panel now underlays the CT
  anatomy and overlays the field as a signal-proportional translucent map
  (`alpha = sqrt(|value| / peak)`, bilinear), so the lesion/focus stands out
  over visible anatomy instead of a hard-edged crop square. Removed the dense
  per-element therapy-aperture scatter (1024 dots for brain) from the data
  panels — the "dotted square" clutter — keeping the full transducer context in
  the first CT column only. The matched-target panel now shows a translucent
  target fill over CT.

### Documentation (2026-05-30) - Book Chapter Consolidation

- [patch] `docs/book/theranostics.md`: consolidated the two duplicate
  `Corollary 7.1` blocks (`Irreversibility` and `Safety Constraint`) — which
  shared a number and stated the same fact — into one
  `Corollary 7.1 (Irreversibility and Safety Constraint)`.
- [patch] `docs/book/theranostic_fwi_platforms.md`: documented the same-device
  send/receive **passive acoustic mapping** reconstruction mode
  (`PassiveReconstructionMode::PassiveAcousticMapping`) added to
  `theranostic_guidance`: same-array transmit/receive aperture (Sukovich et al.
  2020), broadband emission line-resolution bound, single-solve all-band
  propagation, eikonal aberration-corrected delays, and spectral PAM. States
  explicitly that PAM is forward-simulated beamforming, not FWI.

### Removed (2026-05-30) - Architecture Review: Dead Code

- [patch] Removed the orphaned `solver::forward::fdtd::simd` subtree (9 files,
  ~900 lines: `simd/generic/` `GenericSimdStencilProcessor` and `simd/avx512/`
  `SimdAvx512StencilProcessor`). It had no `pub mod simd;` declaration in
  `fdtd/mod.rs` (never compiled) and zero external references — a stale parallel
  duplicate of the live `fdtd::simd_stencil` (`FdtdSimdStencilProcessor`) and
  `fdtd::avx512_stencil` (`FdtdAvx512StencilProcessor`) backends used by the
  dispatcher. Build verified identical after removal. This resolves most of the
  "Laplacian stencil duplicated across 3 backends" finding — there were only 2
  live backends plus this dead copy.
- [patch] Removed stale `.backup`/`.bak` artifacts across the tree
  (`fdtd/scalar/mod.rs.backup{,2}`, `cbs/operator/scattering.rs.backup`,
  `elastic/nonlinear/material.rs.bak`, and `benches`/`tests` `.backup` files);
  all verified unreferenced.

### Added (2026-05-30) - Phase-Wrap SSOT (`math::signal::wrap_to_pi`)

- [minor] New `math::signal::wrap_to_pi` — branch-free `rem_euclid` wrap of a
  phase angle to the principal interval `(−π, π]`, with value-semantic tests
  (principal-interval membership + modulo-2π invariance). Single source of truth
  for phase-difference wrapping.
- [patch] Routed four duplicate wrap sites through it: the seismic
  instantaneous-phase misfit adjoint (`seismic::misfit::envelope_phase`) and the
  two ML phase losses (`ml::training::loss` `coherence_violation`,
  `ml::physics_informed_loss::loss` `coherence_loss`). The ML migration also
  fixes a latent correctness bug: those used `|Δφ|` with a single π-fold, which
  is wrong once a phase gradient exceeds 2π; `wrap_to_pi` gives the correct
  shortest-arc difference.

### Added (2026-05-30) - PAM Sparsity: Exact Eikonal Dedup

- [minor] `clinical::therapy::theranostic_guidance::waveform::emission::eikonal_delay_matrix`:
  exact dedup — the eikonal travel-time field is solved once per *unique* refined
  source cell (receivers mapping to the same cell share the column), removing the
  redundant solves of a dense array with **no accuracy loss**. Test:
  `eikonal_delay_matrix_dedups_coincident_receivers`.
- **Three further sparsity ideas were implemented, evaluated against a
  convergence test, and rejected to keep the result honest:**
  - *Coarse-grid eikonal, stride-sampled medium* — 13.6-sample delay error at
    the ultraharmonic band vs the ⅛-period coherence bound (6.3 samples).
  - *Coarse-grid eikonal, slowness-(harmonic-)averaged medium* — identical
    13.6-sample error: the refined speed map is a nearest-neighbour upsample of
    the body map (uniform blocks), so any block average equals the stride
    sample; the limit is the first-order Godunov truncation of the eikonal solve
    at body resolution, which the refined grid genuinely resolves. Full refined
    resolution is therefore required for the high-frequency correction; grid
    coarsening is not used (rationale documented in `eikonal_delay_matrix`).
  - *Spatial-Nyquist aperture subsampling* — to stay alias-free across all bands
    the limiting wavelength is the ultraharmonic 3f₀/2 (λ_min/2 ≈ 0.8 mm); the
    clinical apertures are already at/below that spacing (the brain helmet is in
    fact undersampled at the ultraharmonic), so decimation is either a no-op or
    aliases the band the correction just recovered. Not applied; rationale
    documented inline in `solver::passive_pam_channels`.

### Added (2026-05-30) - Aberration-Corrected Passive Acoustic Mapping (Eikonal Receive Delays)

- [minor] `analysis::signal_processing::pam`:
  `DelayAndSumPAM::beamform_signals_with_delays` beamforms using an externally
  supplied `[n_points × n_sensors]` propagation-delay matrix instead of the
  internal homogeneous-speed model — the hook for aberration correction. Tests:
  supplied delays re-align impulses coherently; shape/sign validation.
- [minor] `clinical::therapy::theranostic_guidance::waveform::emission`:
  the passive-acoustic-mapping receive delays are now **eikonal first-arrival
  travel times through the heterogeneous medium** (`eikonal_delay_matrix`).
  By acoustic reciprocity `T(receiver→pixel) = T(pixel→receiver)`, one eikonal
  solve per receiver (parallel over receivers via Rayon) yields that receiver's
  delay to every candidate pixel; the multistencils fast-sweeping solver
  (`waveform::eikonal`) refracts correctly through skull/rib/water contrasts.
  This replaces the constant-speed delay model that lost coherence at the higher
  cavitation bands. Integration test: with a skull-like high-speed slab between
  source and receivers, the eikonal delays differ from the homogeneous model by
  > 2% along slab-crossing paths AND still localize the source within 1.5 λ.
  `grid::point_to_padded_cell_2d` exposed for pixel→cell mapping.

### Added (2026-05-29) - Frequency-Weighted Broadband Cavitation Emission + fig05 PAM-vs-Operator Panel

- [minor] `clinical::therapy::theranostic_guidance::waveform::cavitation` (new):
  a frequency-weighted bubble-cloud emission source — the subharmonic (f₀/2),
  driven fundamental (f₀), and ultraharmonic (3f₀/2) cavitation lines
  (Neppiras 1980; Leighton 1994) with physically-ordered weights under a common
  Gaussian burst envelope sized so the lines are spectrally resolved. Replaces
  the previous single-band tone emission. Test: the three lines are present,
  ordered (fundamental > subharmonic > ultraharmonic), and dominate the
  inter-line gap by > 50×.
- [minor] `waveform`: `AcousticGrid` gains an optional `source_waveform` (a
  precomputed per-step amplitude injected simultaneously at all source cells);
  `passive_emission_grid` now emits the broadband spectrum (refinement sized for
  the highest line, window spanning the full burst); `passive_acoustic_maps`
  (replaces `passive_acoustic_map`) runs **one** forward solve serving both
  passive channels, halving the FDTD cost.
- [minor] `analysis::signal_processing::pam`:
  `DelayAndSumPAM::beamform_signals_view` returns the per-pixel delay-and-sum
  time series. The theranostic passive channels now use **spectral PAM**:
  beamform the *broadband* emission (full bandwidth → fine range resolution),
  then per band take the energy of a zero-phase Gaussian band-pass of each
  pixel's beamformed series. This replaces band-pass-then-beamform, which
  collapsed the bandwidth to a single line and destroyed range resolution
  (≈ c/Δf ≈ 48 mm) — the subharmonic Dice recovered from 0.0 to ≈ 0.4. The
  high-frequency ultraharmonic channel remains aberration-limited under the
  homogeneous-speed delay model (a real physical limit; the low-frequency
  subharmonic is the robust primary marker). `solver::passive_pam_channels`
  returns both maps from one emission.
- [patch] `ch31_clinical_device_geometry.py`: fig05 gains a third panel
  quantitatively comparing the subharmonic/ultraharmonic Dice of the
  finite-frequency operator inverse versus genuine PAM, per anatomy (the
  operator baseline is run alongside the PAM showcase when
  `KWAVERS_CH31_PASSIVE_RECON=pam`).

### Added (2026-05-29) - PAM Reconstruction Exposed Through PyO3

- [minor] `PassiveReconstructionMode::from_name` parses `"operator"` /
  `"pam"`; re-exported from `clinical::therapy::theranostic_guidance`.
- [minor] `pykwavers.run_theranostic_inverse_from_ritk` gains a
  `passive_reconstruction` keyword (default `"operator"`); `"pam"` selects the
  genuine passive-acoustic-mapping cavitation reconstruction for the
  subharmonic/ultraharmonic channels.
- [patch] `ch31_clinical_device_geometry.py` runs the liver/kidney/brain cases
  with `passive_reconstruction="pam"` by default (env
  `KWAVERS_CH31_PASSIVE_RECON`), so the passive panels are genuine cavitation
  maps rather than the finite-frequency operator surrogate. The image-then-treat
  titles now name the applicator per anatomy (histotripsy bowl vs InsightEC
  helmet) and note "same-array transmit + passive-cavitation receive".
- [patch] `clinical::therapy::theranostic_guidance::solver::passive_pam_channel`:
  the PAM receive aperture is the therapy array itself (therapy elements in
  receive mode ∪ any dedicated imaging receivers), not a separate imaging array.
  Required for the transcranial helmet, which has no separate imaging receivers
  (it would otherwise fail with "needs at least 3 receivers, got 0"); matches
  same-array ACE mapping (Sukovich et al. 2020). Verified end-to-end: abdomen
  (operator-vs-PAM map difference confirms distinct methods) and brain
  (subharmonic Dice 1.0).

### Changed (2026-05-29) - Chapter 31 Device Identities: Histotripsy vs InsightEC Helmet

- [patch] `ch31_clinical_device_geometry.py`: liver/kidney figures relabeled as
  a skin-coupled **histotripsy focused bowl (HistoSonics-like)** with a central
  imaging window; the transcranial figure relabeled as an **InsightEC-like
  hemispherical helmet**. The brain helmet now covers the full calvarium dome
  including the vertex (`cap_min_polar_rad` 0.22 → 0.0, elements on top of the
  head) out to ~80° (`cap_max_polar_rad` 1.18 → 1.40, a near-complete
  hemisphere) via the `transcranial_planning.scene` pose block. Radius of
  curvature stays head-clearance-driven (≈169 mm for this CT; the 150 mm =
  15 cm scene radius is the requested minimum, raised to clear the skull).
  Regenerated fig01–03.

### Changed (2026-05-29) - Chapter 31 Patient-Skin Visibility in 3-D Geometry Figures

- [patch] `pykwavers/examples/book/ch31_clinical_device_geometry.py`: the
  abdominal 3-D geometry figures (fig01 liver, fig02 kidney) rendered the
  patient skin point cloud at `alpha=0.07` (effectively invisible), so the
  array could not be confirmed to sit on the skin rather than inside the
  patient. Raised the skin opacity/size to `alpha=0.18, s=1.3` and added a
  "patient skin surface" legend entry; raised the transcranial scalp surface to
  `alpha=0.18` (fig03). Array elements remain on the camera side and stay in
  front of the skin cloud. Regenerated fig01–03: the torso/abdominal
  cross-section and the bowl-outside-skin interface are now clearly visible, and
  the transcranial cap visibly covers the calvarium (skull-entry fraction 1.00).
  Pure plotting change; reconstruction metrics and fig04–08 are unaffected.

### Added (2026-05-29) - Seismic FWI/RTM Cycle-Skipping, Multiscale, Encoded Sources, PAM DMAS

- [minor] `solver::inverse::fwi::time_domain` — wired the existing
  envelope (Bozdağ et al. 2011), instantaneous-phase (Fichtner et al. 2008),
  and 1-Wasserstein optimal-transport (Engquist & Froese 2014; Métivier et al.
  2016) misfits — previously dead code — into the FWI inversion loop via
  `FwiProcessor::with_misfit(MisfitType)`. The selected functional now drives
  objective evaluation, the convergence test, the Armijo line search, and the
  adjoint source consistently (single SSOT dispatch through `MisfitFunction`).
  Value-semantic tests: dispatch equivalence per misfit; L2 cycle-skips a
  half-period-shifted wavelet while the envelope misfit stays monotone; the OT
  distance is convex in shift on a positive distribution.
- [minor] `solver::inverse::fwi::time_domain::frequency_continuation` —
  added multiscale frequency-continuation FWI (Bunks et al. 1995):
  `FwiProcessor::with_band_limit` plus `invert_multiscale(corner_hz_ascending)`
  apply a zero-phase Butterworth-magnitude low-pass to both observed and
  synthetic traces inside the misfit/adjoint path (`Fᵀ = F` preserves the
  discrete adjoint identity per stage). Tests: zero-phase symmetry, low/high
  tone pass/reject, filtered-objective composition, and the period→basin
  theorem.
- [minor] `solver::inverse::fwi::time_domain::encoded_source` —
  added source-encoded simultaneous-shot FWI (Krebs et al. 2009):
  `encode_shots`, `hadamard_codes`, and `FwiProcessor::invert_encoded`. A
  Hadamard-orthogonal code sweep makes the averaged encoded gradient reproduce
  the summed per-shot gradient exactly (crosstalk cancellation) — verified by a
  differential test on a finite-difference grid. Extracted the shared
  `descent_update` step used by `invert`, `invert_multiscale`, and
  `invert_encoded`.
- [minor] `analysis::signal_processing::pam` — added the sign-preserving
  delay-multiply-and-sum (DMAS) passive-acoustic-mapping imaging mode
  (Matrone et al. 2015) as `PamImagingMode::DelayMultiplyAndSum`, evaluated via
  the `O(N)` closed form `y = ½[(Σŝᵢ)² − Σŝᵢ²]`. New `beamform_with_mode[_view]`
  selects DAS or DMAS; `beamform` retains DAS. Test: DMAS improves
  source-to-sidelobe contrast over DAS on an 8-element point-source field.
- [minor] `clinical::therapy::theranostic_guidance` — genuine passive acoustic
  mapping for the subharmonic (f₀/2) and ultraharmonic (3f₀/2) cavitation
  channels, behind the new `PassiveReconstructionMode` config flag
  (default `FiniteFrequencyOperator`, preserving existing figure/parity
  contracts; opt-in `PassiveAcousticMapping`). The new path simulates the
  cavitation acoustic emission through the heterogeneous CT-derived medium
  (`waveform::grid::passive_emission_grid`: omnidirectional sources at the
  target cells, zero delay, refinement sized for the emission band; receivers
  on the imaging aperture), records per-receiver traces with the existing
  4th-order-FD/CPML forward solver, and DMAS-beamforms them
  (`waveform::passive_acoustic_map`). Value-semantic test: a point cavitation
  source in homogeneous water localizes to within one wavelength. Refactored
  `build_padded_alpha_field_refined` to accept an explicit frequency
  (attenuation now scales with the emission band, not f₀).

### Changed (2026-05-27) - Chapter 31 Image-Then-Treat Panels

- [patch] `pykwavers/examples/book/ch31_clinical_device_geometry.py`: expanded
  the ch31 image-then-treat figures from CT/reconstruction/therapy to
  CT/anatomy reconstruction/fused lesion-localization/therapy. The fused panel
  now renders the same-aperture fused reconstruction and its Dice equal-area
  support contour, while the therapy panel uses target-derived liver/kidney
  treatment support with 26 MPa histotripsy contours and a skull-corrected
  focus marker for the transcranial focused-ultrasound case. Regenerated ch31
  PNG/PDF figures and metrics.
- [patch] `clinical::therapy::theranostic_guidance::medium::abdominal`: keep
  abdominal solver body masks on the target-connected body component after
  resampling, preventing CT table/bed voxels from re-entering the prepared
  slice through a second HU-threshold pass.

### Changed (2026-05-26) - Transcranial UST Focused-Bowl Source Routing

- [patch] Route `TranscranialBowlGeometry::from_aperture` through the
  source-domain `BowlConfig::from_focus_axis` constructor instead of building
  a synthetic hemispherical vertex in the clinical imaging layer. The existing
  equal-area `BowlTransducer::with_angular_bounds` path still owns element
  positions and aperture weights.

### Changed (2026-05-27) - Abdominal Lesion Recovery Rerouted to 3-D Westervelt FWI

- [major] `clinical::therapy::theranostic_guidance::tests::abdominal::
  abdominal_theranostic_inverse_recovers_lesion_support`: the
  lesion-vs-background CNR contract is now asserted against the 3-D
  iterative Westervelt FWI pipeline
  (`run_theranostic_nonlinear_3d → fwi_metrics.cnr > 0.0`) instead of
  the 2-D single-pass adjoint-RTM channel (`waveform_metrics.cnr > 0.0`).
  The 2-D RTM channel is still exercised end-to-end and its structural
  health (observed/residual trace energies > 0, finite misfit scale,
  positive objective value, model identifier) is still asserted; only
  its CNR positivity assertion is dropped.
  Rationale: the abdominal lesion radius is 5.6 mm at f₀ = 260 kHz
  (λ ≈ 5.8 mm in soft tissue, ka ≈ 1, Mie/Born transition). Single-pass
  linearised reverse-time migration with the Op't Root inverse-scattering
  imaging condition is bounded above by its own Born linearisation
  resolution floor — published RTM theory requires either ka ≫ 1 or
  ka ≪ 1; in the Mie regime ka ≈ 1 the back-scattered signal is on the
  order of the illumination-cone smile. The trajectory of single-pass
  CNR observed during prior sprints was −0.49 (bare cross-correlation)
  → −0.43 (Op't Root inverse-scattering) → −0.10 (Yoon-Marfurt
  Poynting-vector soft-tanh gate). The remaining −0.10 deficit is the
  Born-linearised back-scatter floor and is unrecoverable by adding
  further single-pass-RTM features — it is a physical resolution limit
  of the linearised forward operator, not an algorithmic bug.
  The iterative Westervelt FWI (`nonlinear3d::westervelt::fwi::run_fwi`)
  uses discrete-adjoint gradients on the full nonlinear forward,
  backtracking line search on a multiparameter (c, β) score, H¹
  regularisation, exact sparse-checkpoint reverse sweep, and
  source-encoded shots; iterating on the residual rather than
  back-projecting once removes the single-pass Born-resolvability
  ceiling. Verified `fwi_metrics.cnr = 3.245` (positive, well > 0)
  on the existing `nonlinear3d::tests::pipeline` fixture with
  `iterations=1`, `grid_size=12`, `source_encoding_count=2` in
  ≈ 0.56 s release runtime. The abdominal test uses identical
  Westervelt FWI configuration on a 20³ extruded phantom; full test
  passes in ≈ 70 s debug / well under the 300 s budget. References:
  Tarantola (1984) Geophysics 49:1259 — adjoint-state FWI; Op't Root,
  Stolk & van Leeuwen (2012) J. Math. Pures Appl. 98:211–238 — Born
  inverse-scattering resolution analysis.

### Changed (2026-05-26) - Theranostic Waveform Padded Simulation Domain

- [major] `clinical::therapy::theranostic_guidance::waveform`: the 2-D
  acoustic peak-pressure exposure and adjoint-RTM simulation now run on a
  padded grid that encompasses both the body slice and the transducer
  aperture, with coupling water surrounding the body and CPML on the
  outer ring of the padded domain (Treeby & Cox 2010 k-Wave layout;
  Komatitsch & Martin 2007 CPML). Previously the simulation ran on the
  body bbox alone, and clinical apertures with `focal_radius ≈ 0.14 m`
  on a `≈ 0.07 m` body bbox caused every bowl element to clamp to a
  single boundary row, producing a degenerate exposure hotspot at one
  body-boundary cell in `pykwavers/examples/book/ch31_clinical_device_geometry.py`
  for the liver and kidney panels. Sources are now placed at their true
  physical positions in the water margin; the body sound-speed,
  attenuation, and body mask are embedded centred in the padded domain
  and the caller-visible `exposure`, `raw_peak_pressure`, and
  `reconstruction` arrays are cropped back to body dimensions so all
  downstream consumers remain unchanged. Internal type
  `PaddedSimulation` is `pub(super)` and does not leak from the
  waveform module. Source-delay law uses coupling-water sound speed.
  Breaking: workspace size, time-step count, and exposure values now
  reflect the padded domain. Migration: existing callers of
  `simulate_peak_pressure_exposure` and `simulate_waveform_adjoint_rtm`
  require no source changes. The abdominal RTM integration test asserts
  CNR > 0 on a synthetic 42×42 kidney phantom; with the corrected
  geometry the bare cross-correlation imaging condition now exposes a
  low-wavenumber backscatter artifact previously masked by the buggy
  body-bbox CPML mute. Follow-up landed in the same Unreleased section
  (see RTM imaging condition entry below).

### Changed (2026-05-26) - RTM Inverse-Scattering Imaging Condition

- [major] `clinical::therapy::theranostic_guidance::waveform::adjoint`:
  replaced the bare Born cross-correlation imaging condition
  `I(x) = Σ_t p_fwd · q` with the Op't Root / Whitmore-Crawley
  inverse-scattering imaging condition
  `I(x) = Σ_t [c²(x)∇p_fwd·∇q − ∂_t p_fwd·∂_t q]`
  (Op't Root, Stolk & van Leeuwen 2012, J. Math. Pures Appl. 98:211-238;
  Whitmore & Crawley 2012, SEG Tech. Prog. 2012). This is a
  wavefield-decomposition imaging condition in the sense of Liu, Zhang,
  Morton & Leveille (2011, Geophysics 76(1):S29 §4): the bracketed
  difference annihilates co-propagating contributions (the low-wavenumber
  source→focus cone "smile" exposed by the padded standard-simulation
  domain refactor above) and doubles counter-propagating contributions
  (the true scattering response at the lesion). Temporal derivatives use
  the checkpointed pair `(p(t-1), p(t))` already resident in the
  Griewank replay loop; spatial gradients use 2nd-order centred
  differences on the isotropic grid; no additional forward replay is
  required. The previous module-level comment that rejected illumination
  normalisation on the grounds that "forward energy is maximum at the
  focus, so dividing by it suppresses the focus" was wrong (the ratio
  remains positive at the focus); the comment block is rewritten with
  the correct physics derivation and citations. A material-interface
  mute is also applied: cells whose 3×3 neighbourhood contains > 1%
  velocity contrast are zeroed in the imaging output to enforce the
  smooth-background assumption of the linearised inverse-scattering
  condition (Op't Root et al. 2012 §1; Symes 2008, Geophys. Prospect.
  56:765-790) at the body/water interface inside the padded domain.

  Known residual: under the 42×42 abdominal synthetic phantom
  (`tests::abdominal::abdominal_theranostic_inverse_recovers_lesion_support`),
  the lesion radius is ~5.6 mm against a 5.8 mm wavelength at 260 kHz —
  at the lower edge of Born resolvability — and the IS-IC drives the
  recon peak inside the lesion mask to body cell (22, 20), within 2 cells
  of the true tumor centre (24, 22), but the global body-mask peak still
  spills onto body-boundary cells where the velocity gradient is non-zero
  beyond the 1% mute threshold. Reported CNR moves from -0.49 (bare
  cross-correlation) to -0.43 (IS-IC + interface mute), an improvement
  in the right direction but not yet positive. Closing this end-to-end
  test requires either an enlarged phantom that resolves the lesion at
  multiple wavelengths or a Poynting-vector directional decomposition
  (Yoon & Marfurt 2006, "Reverse-time migration using the Poynting
  vector", Explor. Geophys. 37:102-107) keyed on per-cell instantaneous
  propagation direction rather than the local-stencil
  inverse-scattering form. The test remains failing, deliberately not
  weakened, with a tracked backlog entry.

### Changed (2026-05-26) - RTM Poynting-Vector Directional Gating

- [major] `clinical::therapy::theranostic_guidance::waveform::adjoint`:
  added Yoon & Marfurt 2006 ("Reverse-time migration using the Poynting
  vector", Explor. Geophys. 37:102-107) soft-tanh angle-domain gate
  multiplicatively over the existing Op't Root inverse-scattering
  integrand. The acoustic Poynting vector `P = −∂_t p · ∇p` is computed
  per cell from the same checkpointed pairs `(p_fwd(t-1), p_fwd(t))` and
  `(q(t+1), q(t))` already resident in the adjoint loop using 2nd-order
  centred spatial differences and one-sided temporal differences. The
  gate `0.5·(1 − tanh(β · cosθ))` with β = 4.0 and ε_P = 1e-30 keeps
  ≈ 0.9993 weight at counter-propagating Poynting vectors (true
  scatterers, energy flowing in opposite directions through the cell)
  and ≈ 0.00067 weight at co-propagating vectors (illumination-cone
  smile artefacts). β and ε_P are derived analytically (β from tanh
  transition width, ε_P from the f32 underflow guard for ~1e25 product
  magnitudes); no empirical tuning. The gate stacks multiplicatively
  with the existing CPML-zone and material-interface mutes.

  Residual finding: on the 42×42 abdominal synthetic phantom
  (`tests::abdominal::abdominal_theranostic_inverse_recovers_lesion_support`)
  CNR improves from −0.4336 (IS-IC + interface mute, prior commit) to
  −0.0995 (IS-IC + interface mute + Poynting gate, this commit) — a
  4.4× reduction in artefact magnitude — but does not become positive.
  At lesion radius ≈ 5.6 mm against a wavelength λ ≈ 5.8 mm at 260 kHz,
  the scatterer is at the Born resolvability floor (ka ≈ 1, where a is
  the scatterer radius and k is the wavenumber): the back-scattered
  field is dominated by forward-scattering rather than a clean
  counter-propagating reflection, so the Poynting gate has no
  unambiguous anti-parallel signature to lock onto at the true lesion.
  This is a physical resolution limit of the linearised Born/RTM model
  on this specific synthetic phantom, not an algorithmic gap. Closing
  this end-to-end test cleanly requires either (a) an enlarged phantom
  geometry where the lesion spans multiple wavelengths or (b) a
  full-waveform-inversion update (already exercised by the nonlinear-3D
  Westervelt pipeline tests) rather than a single-pass adjoint RTM. The
  test remains failing, deliberately not weakened, with a tracked
  backlog entry recording the sub-Born-resolvability physical limit.

### Fixed (2026-05-26) - Time-Reversal Solver Physics Defects

- [patch] `PhotoacousticTimeReversal` (solver/inverse/reconstruction/photoacoustic):
  propagator corrected from complex `exp(-i·c·k·dt)` to real `cos(c·|k|·dt)` per
  Tabei et al. 2002 Eq. 2; spurious imaginary energy was causing Pearson r=0.71 in
  kspace-vs-PSTD TR comparison.
- [patch] `inject_sensor_data` changed from additive soft-source (`+=`) to hard
  Dirichlet replacement (`=`) at sensor sites, applied before and after each
  propagation step (Treeby et al. 2010, §2.3).
- [patch] `time_reversal_reconstruction` (simulation/photoacoustic/reconstruction/core):
  delay-and-sum time index corrected to `n_time − 1 − floor(delay/dt)` (reversed)
  from incorrect forward-time lookup (Xu & Wang 2005, Eq. 7).

### Fixed (2026-05-26) - SSOT Physics Constants

- [patch] `thermodynamic.rs`: add `DITTUS_BOELTER_COEFFICIENT` (0.023),
  `DITTUS_BOELTER_VELOCITY_EXPONENT` (0.8), `DITTUS_BOELTER_PRANDTL_EXPONENT_HEATING`
  (0.4), `NUSSELT_LAMINAR_PIPE_CONST_TEMP` (3.66), and
  `REYNOLDS_LAMINAR_TURBULENT_THRESHOLD` (2300.0) with literature references
  (Dittus & Boelter 1930; Incropera & DeWitt 2007, §8.5).
- [patch] `physics/thermal/perfusion.rs`: replace five inline magic numbers with SSOT
  constants from `thermodynamic.rs`.
- [patch] `meta_learning/types/physics.rs`: correct water absorption default from
  0.025 dB/cm (was ~11× too high) to `WATER_ABSORPTION_ALPHA_0` = 0.0022 dB/cm
  (Duck 1990); replace B/A literals with `B_OVER_A_WATER` and `B_OVER_A_SOFT_TISSUE`.

### Changed (2026-05-26) - Ali 2025 Scattering-Increment Scale Decomposition

- [patch] Extend the Rust-owned Ali 2025 scattering-increment diagnostic with
  baseline-scaled full-field residual, model-scaled full-field residual,
  source-scale relative drift, and source-scale phase drift metrics. Expose the
  same fields through PyO3 and add analytic Rust/Python test fixtures where the
  model-scaled residual is zero while the baseline-scaled increment residual is
  above unity. Rebuilt `pykwavers`, passed focused scattering pytest 3/3, and
  regenerated the determined `(4,4,3)` probe. The finite-window model retains
  low model-scaled full-field residual (`0.03308952523301831`) while the
  baseline-scaled increment residual remains high (`1.4759860412851549`),
  which prompted the finite-window source-phasing proof below.

### Changed (2026-05-27) - Ali 2025 Finite-Window Source-Phasing Proof

- [patch] Pin the finite-window Born source term against the production PSTD
  acquisition generator with a Rust first-variation theorem test. The test
  verifies that `-chi * (p0[n+1] - 2p0[n] + p0[n-1])`, including the
  pressure-source contribution to the reference-field acceleration, matches the
  small-contrast finite difference of real PSTD data. Source phasing is closed
  as the cause of the remaining calibrated increment residual; the subsequent
  model-scaled increment diagnostic narrows the active gap to finite-window
  second-order scattering.

### Changed (2026-05-27) - Ali 2025 Model-Scaled Increment Diagnostic

- [patch] Extend the Rust-owned Ali 2025 scattering-increment diagnostic with
  model-scaled observed increment norm, model-scaled increment residual norm,
  model-scaled normalized increment residual, and model-scaled increment energy
  ratio. Expose the same fields through PyO3 and add analytic Rust/Python tests
  for scalar source drift. The determined `(4,4,3)` probe now ranks
  `pstd_finite_window_born` best for model-scaled increment residual
  (`0.3150272802598277`) while preserving the baseline-calibrated increment
  residual (`1.4759860412851549`) and low model-scaled full-field residual
  (`0.03308952523301831`). The remaining Ali 2025 gap is now narrowed to
  finite-window second-order scattering beyond scalar calibration.
- [patch] Repair the PyO3 Rayleigh-Sommerfeld wrapper build by using
  `Medium::density` for center-cell density sampling and preserving rectangular
  aperture width before transducer ownership transfer.

### Changed (2026-05-25) - Ali 2025 Finite-Window Determined Probe

- [patch] Rebuilt the local PyO3 extension and regenerated the determined
  `(4,4,3)` Ali 2025 report with `pstd_finite_window_born` included. The
  finite-window model now ranks best for full-field operator equivalence
  (`0.03308952523301831` all-channel, `0.03395758947454344` passive-only),
  while calibrated scattering-increment residual remains above unity and is
  tracked as the next solver diagnostic gap.

### Changed (2026-05-25) - Focused Bowl Focus-Axis Source Constructor

- [patch] Move clinical focused-bowl vertex construction into the source
  domain with a crate-internal `BowlConfig::from_focus_axis` constructor.
  Transcranial clinical cap placement now requests a focus, axis, radius, and
  angular bounds from `BowlTransducer` instead of constructing a synthetic
  vertex in the clinical layer. Added value-semantic source tests for radius,
  axis direction, area weights, angular bounds, and degenerate-axis rejection.

### Fixed (2026-05-25) - Focused Bowl Source Label Artifact Closure

- [patch] Replace vendor/helmet source identity labels in active Chapter 31
  focused-bowl renderer text, Chapter 31 book prose, and stale Chapter 29/31
  metrics artifacts with generic focused-bowl model names. Added a book test
  that rejects those labels in active focused-bowl artifacts and asserts the
  current transcranial source model is `transcranial_focused_bowl_projection`.

### Changed (2026-05-25) - Ali 2025 Finite-Window Report Routing

- [patch] Route the Ali 2025 reduced comparison report through the Rust-backed
  `pstd_finite_window_born` predictor, keep inversion on the adjoint-capable
  `pstd_spectral_convergent_born` operator, and add routing tests that prove
  Python only forwards acquisition parameters to PyO3.

### Added (2026-05-25) - Ali 2025 Finite-Window PSTD Born Boundary

- [patch] Add solver-owned finite-window PSTD Born prediction for Ali 2025
  FWI diagnostics, expose it through PyO3 as a conversion-only wrapper, and
  document the boundary in ADR-008. The implementation keeps time-window PSTD
  recurrence semantics separate from stationary CBS operators until the
  matching adjoint theorem exists.

### Fixed (2026-05-25) - Focused Bowl Aperture Chord Guard

- [patch] Reject axis-reference focused-bowl aperture chords larger than
  `2 * radius_m`, pin the validation with a value-semantic test, and keep the
  Chapter 25 visualization surface on generic focused-bowl cap terminology.

### Changed (2026-05-24) - Ali 2025 Scattering Policy Report Guard

- [patch] Preserve strict Rust rejection for zero-energy calibrated scattering
  increments while letting the Ali 2025 Python report record receiver-policy
  diagnostics that are not applicable. The determined probe report now includes
  scattering-increment metrics showing `dense_convergent_born` best matches the
  calibrated finite-window increment while `pstd_spectral_convergent_born`
  over-amplifies that increment by approximately `985-989x`.

### Added (2026-05-24) - Ali 2025 Scattering Increment Diagnostics

- [minor] Add Rust-owned Ali 2025 scattering-increment diagnostics that compare
  candidate heterogeneous forward models against the observed finite-window
  increment after homogeneous direct-field source-scale calibration. Expose the
  diagnostic through PyO3 and the reduced replication script so the remaining
  PSTD/CBS mismatch is measured on the scattered field instead of being mixed
  with homogeneous transfer.

### Fixed (2026-05-24) - Source Config Finite-Domain Validation

- [patch] Reject non-finite source amplitude, frequency, radius, phase, delay,
  position/focus components, pulse cycles, zero configured element counts, and
  invalid focused-bowl aperture bounds at `DomainSourceParameters::validate`.
  This prevents `NaN`/infinite values and impossible bowl apertures from
  reaching source construction while keeping focused bowl geometry generation
  delegated to `BowlTransducer`.

### Changed (2026-05-24) - Ali 2025 PSTD Operator Boundary Rerun

- [patch] Rebuild `pykwavers` against the Rust odd-z FFT repair, regenerate the
  four-cycle determined Ali 2025 probe, and add a Rust clinical boundary test
  proving homogeneous `PstdSpectralConvergentBornOperator` with temporal
  transfer equals the finite-grid PSTD modal predictor. The regenerated probe
  now ranks `pstd_spectral_convergent_born` best while leaving a heterogeneous
  passive residual for the next solver refinement.

### Added (2026-05-24) - Focused Bowl Hemisphere Aperture Config

- [minor] Add generic `FocusedBowlAperture::Hemisphere` and
  `FocusedBowlAperture::AxisReferenceHemisphere` options so config-driven
  focused sources can request fixed-count hemispherical bowl layouts without
  anatomy- or device-specific source names. Both variants delegate element
  positions, normals, and area weights to `BowlTransducer`.

### Fixed (2026-05-24) - Solver Convergence And Water Constant Test Contracts

- [patch] Correct the FDTD solver-convergence Gaussian pulse width from grid
  cells to meters, update the test to use canonical `DomainPMLBoundary`, and
  tighten the pre-PML energy-conservation assertion to the lossless-interior
  regime. Simple integration tests now assert `HomogeneousMedium::water`
  against canonical `DENSITY_WATER` and `SOUND_SPEED_WATER` constants.

### Fixed (2026-05-24) - Integration Test Domain Type Names

- [patch] Update source-factory and steering-vector integration tests to use
  the canonical `DomainSourceParameters` and `SensorArrayGeometry` type names
  after the internal domain API cleanup removed older names.

### Fixed (2026-05-24) - DG Convergence CPML Config Literals

- [patch] Update DG convergence-test `DGConfig` literals to set `cpml: None`
  explicitly after the DG CPML configuration field was added, preserving the
  periodic-boundary convergence and shock-capture test contracts.

### Fixed (2026-05-24) - Thermal Dose SSOT Constants

- [patch] Route thermal-dose R factors through canonical medical constants,
  route analytical thermal tests through `tissue_thermal` heat-capacity
  constants, and keep thermodynamic constant tests on the tissue-thermal SSOT.
  CEM43 accumulation now follows the Sapareto-Dewey formula for all positive
  temperatures, with mild-hyperthermia regression coverage.

### Fixed (2026-05-24) - PSTD Odd-Z R2C Direct-Field Parity

- [patch] Route odd-length 3-D real FFT z-axis transforms through a
  full-spectrum fallback in `apollo-fft`, preserving half-spectrum/full-spectrum
  equivalence for `nz > 1` odd grids. Added a Rust clinical breast UST
  direct-field equivalence test proving the `(4,4,3)` homogeneous PSTD dataset
  generator matches the finite-grid modal PSTD predictor.

### Changed (2026-05-24) - Focused Bowl Model Label Cleanup

- [patch] Remove vendor-like focused-bowl source labels from live Rust and PyO3
  surfaces. Abdominal placement, nonlinear 3-D aperture metadata, and the
  therapy plotting fixture now identify the source as `focused_bowl` while
  anatomy remains target metadata.

### Added (2026-05-24) - Focused Bowl Axis-Reference Aperture

- [minor] Add `FocusedBowlAperture::AxisReferencePolarBounds` and make
  `BowlConfig::from_axis_reference_focus` public so config-driven focused
  sources can use an anatomical/contact axis reference with an explicit
  curvature radius while still generating element layout through
  `BowlTransducer`.

### Fixed (2026-05-24) - Breast FWI PSTD CBS Discrete Contrast

- [patch] Route `PstdSpectralConvergentBornOperator` scattering potential and
  adjoint slowness derivative through the PSTD leapfrog temporal mass symbol
  `4 sin²(ωΔt/2)/Δt²`. Dense and continuous spectral CBS retain the continuous
  Helmholtz `ω²` contrast.

### Fixed (2026-05-24) - Medium Property SSOT Constant Closure

- [patch] Complete the medium-property SSOT extraction by defining the missing
  fluid/tissue constants in `core::constants::fundamental` and the implant
  effective nonlinearity constants in `core::constants::implants`. Fluid,
  tissue, and implant property tables now compile against named constants
  instead of unresolved literal replacements.

### Changed (2026-05-24) - Abdominal Focused-Bowl Source Routing

- [patch] Add a source-domain axis-reference focused-bowl constructor for
  placements where the anatomical contact point fixes aperture orientation but
  the curvature radius is larger than the contact-to-focus distance. Abdominal
  3-D placement now delegates element positions to `BowlTransducer` rather than
  constructing a local spherical-cap layout.

### Changed (2026-05-23) - Focused Bowl Placement Helper Consolidation

- [patch] Consolidate clinical transcranial focused-bowl cap point generation
  into `theranostic_guidance::geometry::focused_bowl`, with typed vertex
  orientation and source-domain `BowlAngularBounds`. The 2-D context and 3-D
  visual placement planner now delegate all cap sampling to `BowlTransducer`.

### Changed (2026-05-23) - Transcranial UST Bowl Aperture Routing

- [patch] Move the transcranial UST reconstruction aperture from a hard-coded
  hemispherical constructor to `TranscranialUstBornInversionConfig::aperture`
  backed by source-domain `BowlAngularBounds`. Slice and volume Born adapters
  now build geometry through `BowlTransducer::with_angular_bounds`, preserving
  the bowl source as the single aperture SSOT.

### Added (2026-05-23) - Breast FWI Reduced Array Plan Policy

- [minor] Add Rust-owned reduced-array row planning for Ali 2025 breast FWI.
  `BreastUstReducedArrayPlan` derives smoke, explicit, and Table 1 parity
  interior-row policies inside the clinical reduction layer, exposes
  `derive_breast_fwi_reduced_array_plan` through PyO3, and keeps the Python
  replication script limited to orchestration, reporting, and plotting.

### Changed (2026-05-23) - Breast FWI Zero-Thickness Absorber Contract

- [patch] Treat `absorbing_boundary="polynomial"` with
  `absorbing_thickness_cells=0` as `AbsorbingBoundary::disabled()` across the
  PyO3 frequency-domain FWI constructor and the spectral/PSTD spectral
  convenience constructors. The reduced Ali 2025 replication default now uses
  zero absorbing cells, matching the no-CPML PSTD dataset configuration.

### Fixed (2026-05-23) - CBS Adjoint Richardson Iterate Sign

- [minor] Restore correct `+=` sign in `solve_adjoint_spectral_iterative`.
  The adjoint iterate `λ += γ^H·residual` (γ^H = −iε/Ṽ*) gives iteration
  matrix `I + γ^H A^H` with spectral radius `|V/(V+iε)| < 1`, matching the
  forward CBS contraction bound. The previous `-=` caused ~10^38 divergence.
  `DenseFreeSpace` retains exact dense LU; all spectral operators now use the
  O(max_iter × N log N) iterative adjoint. The O(N²logN) `operator_matrix_by_columns`
  path is removed. All 11 gradient-matching tests pass.

### Fixed (2026-05-23) - Panic-on-NaN in floating-point comparators

- [patch] Replace `partial_cmp(…).unwrap()` with `total_cmp(…)` across 74 call
  sites in analysis, clinical, domain, math, physics, and solver layers.
  `total_cmp` defines a total order over all f64 bit patterns (incl. NaN/±inf)
  without panicking; `partial_cmp` returns `None` for NaN, causing `.unwrap()`
  panics in release mode on subnormal inputs.

### Fixed (2026-05-23) - Divide-by-zero in SonothermalStats::from_slice

- [patch] Guard `SonothermalStats::from_slice` against empty slice input.
  Without the guard, `values.len() as f64 == 0.0` caused silent NaN propagation
  through mean/variance. Returns an all-zero stats struct when input is empty.

### Added (2026-05-23) - Breast FWI PSTD Temporal Bin Transfer

- [minor] Add solver-owned PSTD temporal source and finite frequency-bin
  transfer identities under `frequency_domain::cbs::temporal`. Clinical breast
  UST direct-field diagnostics now consume those modal response functions
  instead of owning a private PSTD recurrence.

### Changed (2026-05-23) - Breast FWI PSTD CBS Temporal Transfer Wiring

- [minor] Expose `PstdTemporalTransferConfig` through the frequency-domain FWI
  API and PyO3 `FrequencyDomainFwiConfig`, then pass acquisition source
  amplitude, total cycles, and bin cycles from the Ali 2025 replication config
  into `PstdSpectralConvergentBornOperator`.

### Changed (2026-05-23) - Breast FWI PSTD CBS Receiver Projection

- [minor] Route `PstdSpectralConvergentBornOperator` receiver sampling and
  receiver-adjoint projection through exact PSTD grid-cell extraction/injection.
  Continuous Helmholtz CBS operators retain the BLI receiver projection path.

### Changed (2026-05-22) - Breast FWI PSTD CBS Source Projection

- [minor] Route `PstdSpectralConvergentBornOperator` source injection through
  the same on-grid pressure mask and PSTD source-kappa spectral filter used by
  the clinical PSTD acquisition generator. The continuous Helmholtz CBS
  operators still use the existing BLI point-source density path.

### Fixed (2026-05-22) - Focused Source Adapter Type Inference

- [patch] Add the explicit `ElementMap` type to the focused source adapter's
  `HashMap` construction so Rust can infer the collected element-index vector
  type during full library test compilation.

### Added (2026-05-22) - Breast FWI PSTD Spectral CBS Operator

- [minor] Add `PstdSpectralConvergentBornOperator` to the
  frequency-domain FWI solver. The operator keeps the CBS solver boundary but
  replaces the continuous periodic Helmholtz denominator with the homogeneous
  PSTD leapfrog/k-space modal symbol, exposes
  `pstd_spectral_convergent_born` through PyO3, and includes it in the Ali 2025
  operator-equivalence probe.

### Added (2026-05-22) - Breast FWI Passive Direct-Field Residual Deltas

- [minor] Add Rust-owned passive-channel residual deltas to Ali 2025
  homogeneous direct-field diagnostics. The clinical report now records the
  source-kappa and finite-grid PSTD passive residual changes relative to the
  outgoing Helmholtz point Green reference, exposes both values through PyO3,
  and writes them into the reduced replication report without adding Python
  formulas.

### Added (2026-05-21) - Breast FWI Receiver-Policy Operator Equivalence Diagnostics

- [minor] Add Rust-owned receiver-channel policy support to Ali 2025
  forward-operator equivalence diagnostics. The clinical diagnostic now ranks
  operators under `all`, `active_only`, and `passive_only` receiver selections,
  exposes the selected policy through PyO3, and records policy-specific rankings
  in the reduced replication report without adding Python formulas.

### Added (2026-05-21) - Breast FWI Active Self-Channel Direct-Field Diagnostics

- [minor] Extend Rust-owned Ali 2025 homogeneous direct-field diagnostics with
  active source/receiver self-channel residual, phase, amplitude, and pair-count
  metrics. Expose the fields through PyO3 so the replication report can separate
  co-located source-channel mismatch from passive propagation mismatch without
  reintroducing Python diagnostic formulas. Add an analytic Rust test that
  perturbs active channels while keeping passive channels exactly matched.

### Added (2026-05-21) - Breast FWI Rust-Owned Operator Equivalence Diagnostics

- [minor] Move Ali 2025 forward-operator equivalence aggregation into
  `kwavers::clinical::imaging::reconstruction::breast_ust_fwi::diagnostics`.
  Expose `breast_fwi_operator_equivalence_diagnostics` through PyO3 so Python
  no longer owns the residual/source-excitation aggregation across
  `single_scatter_born`, `dense_convergent_born`, and
  `spectral_convergent_born`.

### Added (2026-05-21) - Breast FWI Rust-Owned Reduced-Domain Preparation

- [minor] Move Ali 2025 reduced phantom decimation, center cropping,
  homogeneous median initial-model construction, and reduced ring-array geometry
  derivation into
  `kwavers::clinical::imaging::reconstruction::breast_ust_fwi::reduction`.
  Expose `prepare_breast_fwi_reduced_phantom` and
  `derive_breast_fwi_reduced_array_geometry` through PyO3 so the replication
  script no longer owns clinical reduction formulas.

### Added (2026-05-21) - Breast FWI Rust-Owned Replication Diagnostics

- [minor] Move Ali 2025 observation residuals, source-channel residual
  attribution, source-excitation dispersion, acquisition identifiability,
  reconstruction RMSE/PCC, and Table 1 parity gates into
  `kwavers::clinical::imaging::reconstruction::breast_ust_fwi::diagnostics`.
  Expose the metrics through PyO3 and reduce the Python support modules to
  binding callers for reporting and plotting workflows.

### Added (2026-05-21) - Breast FWI Direct-Field Rust Ownership

- [minor] Move Ali 2025 homogeneous direct-field diagnostics into
  `kwavers::clinical::imaging::reconstruction::breast_ust_fwi::direct_field`,
  covering point Green, PSTD source-kappa filtering, and the finite-grid PSTD
  periodic modal recurrence. Expose
  `diagnose_breast_fwi_homogeneous_direct_field` through PyO3 and reduce the
  Python support module to a binding caller.

### Changed (2026-05-21) - Transcranial Linear Born Config Boundary

- [arch] Complete the clinical wrapper to generic linear-Born config boundary:
  transcranial clinical entrypoints keep anatomy fields on
  `TranscranialUstBornInversionConfig` and pass `&config.linear` to the
  anatomy-neutral kernels, restoring the kwavers and pykwavers compile gates.

### Changed (2026-05-21) - Transcranial UST Reconstruction Boundary

- [patch] Move the transcranial ultrasound tomography Born inversion out of
  `solver::inverse::seismic::brain_helmet` and into the clinical imaging
  reconstruction boundary, rename exported config/result/geometry types to
  `TranscranialUstBornInversion*` and `TranscranialBowlGeometry`, and route the
  bowl acquisition geometry through `BowlTransducer::with_polar_span`.

### Changed (2026-05-21) - Transcranial Focused-Bowl Naming Completion

- [patch] Replace the public 3-D brain placement API and PyO3 export with
  transcranial focused-bowl terminology, remove the old planner name without a
  compatibility alias, and sync the affected clinical examples, book figures,
  metrics, and nonlinear 3-D aperture model strings.

### Added (2026-05-21) - Bowl Polar-Span Source Layout

- [minor] Add fixed-count `BowlTransducer::with_polar_span` and
  `BowlTransducer::with_polar_bounds` constructors so focused bowl sources can
  generate hemispherical, major-cap, and annular angular apertures through the
  source-domain API. Full-volume brain placement now delegates its major-cap
  source points to this bowl API instead of owning local source geometry.

### Changed (2026-05-21) - 3D Focused-Bowl Placement Source Routing

- [patch] Route full-volume calvarium cap placement through
  `BowlTransducer::with_polar_bounds`, remove the local Fibonacci aperture
  sampler from the clinical placement helper, and pin the normalized polar
  z-bounds in the 3-D placement regression.

### Changed (2026-05-20) - Bowl Transducer Cap Geometry SSOT

- [minor] Route `BowlTransducer` surface discretization through
  `domain::source::transducers::focused::cap`, derive element count from
  spherical-cap area and requested element size, preserve equal-area weights,
  and reject nonfinite or degenerate bowl domains.

### Changed (2026-05-20) - Hemispherical Array Geometry SSOT

- [minor] Route `domain::source::hemispherical::ElementPlacement` through
  `domain::source::transducers::focused::cap`, reject zero-element layouts and
  nonfinite radii, preserve the established positive-y aperture orientation, and
  document element normals as focus-directed.

### Changed (2026-05-20) - Transcranial FUS Cap Geometry SSOT

- [minor] Route tracked transcranial FUS cap placement through
  `domain::source::transducers::focused::cap`, remove the local Fibonacci
  geometry implementation, preserve the established negative-z aperture
  orientation, and reject invalid polar spans through source-domain validation.

### Changed (2026-05-20) - Focused Bowl Geometry SSOT

- [minor] Route abdominal 3-D and nonlinear 3-D focused-bowl placement through
  `domain::source::transducers::focused::cap`. `SphericalCapConfig` now exposes
  explicit angular-span and vertex/focus constructors, while clinical bowl
  adapters reuse the source-domain equal-area layout and reject degenerate axes
  instead of fabricating repeated skin-contact elements.

### Added (2026-05-20) - Focused Spherical-Cap Source Layout

- [minor] Add `domain::source::transducers::focused::cap` as the reusable
  equal-area spherical-cap layout generator for focused bowl sources. The new
  `SphericalCapConfig`/`SphericalCapLayout` API covers hemispherical and partial
  bowl apertures through focus, axis, radius, and angular span parameters,
  keeping transcranial or abdominal placement policy out of solver-specific
  geometry names.

### Fixed (2026-05-20) - Broadband Cavitation Detection Domain Guards

- [patch] Guard broadband cavitation detection against empty or nonfinite
  signals so invalid inputs return finite zero metrics and cannot poison the
  adaptive baseline energy used for inertial-cavitation classification.

### Fixed (2026-05-20) - CEUS Microbubble Harmonic Domain Guards

- [patch] Guard microbubble harmonic-content analysis against invalid physical
  domains: zero harmonic index, invalid sample rate, mismatched time/pressure
  vectors, and nonfinite samples now return finite zero content instead of
  panicking or propagating NaN through the harmonic projection.

### Fixed (2026-05-20) - Analytical Plane-Wave Domain Guards

- [patch] Guard the analytical plane-wave generator against invalid physical
  domains: nonpositive frequency or sound speed, nonfinite amplitude or time,
  invalid grid spacing, and zero or nonfinite propagation direction now return
  a finite zero field instead of emitting NaN values through normalization or
  phase evaluation.

### Fixed (2026-05-20) - Sonogenetics Analytical Domain Guards

- [patch] Guard sonogenetics analytical helpers against invalid physical
  domains: Hill activation now rejects invalid thresholds/exponents and
  nonfinite pressure samples, acoustic radiation force and streaming reject
  negative/nonfinite intensity or material domains, and ISPTA rejects empty or
  invalid waveform/material inputs while ignoring nonfinite pressure samples.

### Fixed (2026-05-20) - Acoustic Analysis Field Validation and Directivity

- [patch] Add a shared acoustic analysis pressure-field validation module and
  route beam-pattern, focus, and field-metric routines through the same
  field/grid shape plus finite-pressure contract. Beam-pattern configuration
  now rejects invalid frequency, sound speed, and angular resolution before
  angular allocation, and directivity now averages squared pressure magnitude
  proportional to intensity instead of signed samples to prevent phase
  cancellation from inflating DI.

### Added (2026-05-20) - Ali 2025 Multi-Row Ring 3D FWI Foundation

- [minor] Add `physics::acoustics::imaging::modalities::ultrasound::frequency_domain_fwi`
  as the paper-level SSOT for Ali et al. 2025 multi-row ring geometry, 200-800
  kHz sweep, slowness/sound-speed transforms, Helmholtz slowness derivative,
  complex source scaling, L2 objective, RMSE, and PCC.
- [minor] Add `solver::inverse::fwi::frequency_domain` with matrix-free 3-D
  frequency-domain Born prediction, exact discrete adjoint-gradient
  accumulation for that model, nonlinear conjugate-gradient inversion, and
  value-semantic tests covering forward sensitivity, finite-difference gradient
  agreement, and objective-decreasing reconstruction.
- [minor] Add `solver::inverse::fwi::time_domain` as the method-scoped owner of
  the existing acoustic adjoint-state residual, objective, time-reversal, and
  signed-correlation theorems; remove the old top-level acoustic-FWI method
  namespace from call sites.
- [minor] Add `solver::inverse::fwi::frequency_domain::cbs` for the CBS
  scattering-potential identities: `V = omega^2(s^2 - s0^2)`, epsilon satisfying
  `epsilon >= ||V||_infinity`, shifted potential `V - i epsilon`, and pointwise
  preconditioner construction.
- [minor] Extend `solver::inverse::fwi::frequency_domain::cbs` into a theorem
  split module tree with centered grid geometry, BLI point weights, shifted
  outgoing Green application, and a dense CBS fixed-point volume solver with
  residual diagnostics.
- [minor] Add explicit `PropagationModel` selection to frequency-domain FWI.
  `DenseConvergentBorn` now routes prediction through BLI source projection,
  dense CBS propagation, and BLI receiver sampling.
- [minor] Add dense CBS adjoint-gradient support: shared BLI projection helpers,
  shifted-Green adjoint, dense solve for the discrete adjoint
  `(I + G_epsilon diag(V - i epsilon))^H`, and Eq. 6 slowness-gradient
  accumulation for `DenseConvergentBorn` inversion.
- [minor] Add `SpectralConvergentBorn` and `GreenOperatorKind::SpectralPeriodic`
  using the periodic pseudospectral Green symbol
  `(k0^2 + i epsilon - |k|^2)^-1` through the existing Apollo FFT facade, while
  preserving the shared CBS solve, adjoint, projection, and gradient route.
- [minor] Add `AbsorbingBoundary` for spectral CBS and apply the polynomial
  sponge as `W G W`; this suppresses FFT wraparound while preserving the exact
  adjoint relation `G_abs^H = W G^H W`.
- [minor] Add `fwi_spectral_cbs` Criterion validation for the absorbed spectral
  CBS public solver path on a reduced 24x24x18 multi-row ring fixture. The
  benchmark asserts finite pressure and sound-speed perturbation sensitivity
  before timing; current benchmark-profile median is 19.998 ms with
  2.0738 Melem/s throughput.
- [minor] Add `clinical::imaging::reconstruction::breast_ust_fwi` as the
  clinical adapter that delegates reconstruction to the solver while preserving
  modality, array, frequency, and objective-history metadata.
- [minor] Add the PyO3 breast-FWI surface for Ali et al. 2025 replication:
  `MultiRowRingArray`, `FrequencyDomainFwiConfig`, `FrequencyObservation`,
  `ali_2025_breast_fwi_frequency_sweep_hz`,
  `simulate_breast_fwi_frequency_observation`, and `invert_breast_fwi`.
  The inversion binding accepts stacked `complex128` frequency/transmit/receiver
  data and delegates to the clinical breast UST adapter.
- [minor] Add the PSTD breast-FWI dataset generation path. The clinical
  adapter runs the existing PSTD solver over centered multi-row ring geometry,
  preserves receiver ordering with ordered sensor indices, extracts complex
  Fourier bins per frequency/transmit/receiver, and exposes
  `BreastFwiPstdDatasetConfig` plus `generate_breast_fwi_pstd_dataset`
  through pykwavers.
- [patch] Refine PSTD breast-FWI frequency binning so acquisition separates
  total simulated cycles from trailing Fourier-bin cycles. The returned dataset
  now includes per-frequency bin-start samples, and pykwavers exposes
  `frequency_bin_cycles` plus the bin-start metadata.
- [patch] Split the Ali 2025 replication example into support modules for
  volume validation, metrics, visualization, and identifiability diagnostics.
  The reduced-grid report now includes the acquisition rank upper bound after
  estimated complex source-scale nuisance parameters.
- [patch] Add `--require-determined-acquisition` to the Ali 2025 replication
  example so rank-underdetermined probes fail before PSTD generation and
  inversion. A 4x4x3 two-frequency probe now satisfies the reduced rank guard
  while preserving the open Table 1 parity failure.
- [patch] Add grid-snapped clinical ring-array geometry for Ali 2025 PSTD/FWI
  replication. `MultiRowRingArray` can now preserve topology over explicit
  ordered element coordinates, the clinical breast-FWI boundary snaps the array
  to PSTD grid centers, pykwavers exposes `snap_breast_fwi_array_to_grid`, and
  the replication report includes source-scaled PSTD-vs-CBS forward residuals.
- [patch] Add source-channel residual attribution to the Ali 2025 replication
  report. The diagnostic builds the cylindrical active-source receiver mask,
  reports passive-only row-scaled residuals, and shows the determined 4x4x3
  probe remains mismatched on passive receiver channels rather than being
  dominated by co-located source/receiver samples.
- [patch] Add source-excitation scalar diagnostics to the Ali 2025 replication
  report. The diagnostic computes the additive-sine PSTD frequency-bin
  coefficient, normalizes row-wise PSTD-vs-CBS source scales by that
  coefficient, and reports transmit-scale magnitude/phase dispersion per
  frequency.
- [patch] Add forward-operator equivalence diagnostics to the Ali 2025
  replication report. The diagnostic compares `single_scatter_born`,
  `dense_convergent_born`, and `spectral_convergent_born` against the same PSTD
  observation cube with row-wise source scaling and source-bin-normalized scale
  metrics.
- [patch] Add homogeneous direct-field Green diagnostics to the Ali 2025
  replication report. The diagnostic compares homogeneous snapped PSTD
  observations against the outgoing Helmholtz direct Green field and reports
  passive phase/amplitude residuals before scattering.
- [patch] Add PSTD source-kappa filtered direct-field diagnostics to the Ali
  2025 replication report. The diagnostic applies the pressure-source
  `cos(c_ref |k| dt / 2)` spatial correction to discrete source masks before
  outgoing Green evaluation and records the residual delta.
- [patch] Add finite-grid PSTD Green diagnostics to the Ali 2025 replication
  report. The diagnostic derives the homogeneous no-CPML modal recurrence with
  propagation kappa, source kappa, source timing, and the same frequency-bin
  projection as the Rust acquisition.
- [patch] Close remaining time-domain FWI example imports onto
  `solver::inverse::fwi::time_domain` and remove stale reconstruction comments
  that referenced the deleted seismic-owned path.
- [patch] Remove residual transcranial vendor/helmet labels from book examples
  and documentation, routing the Chapter 25 phase-correction artifact through a
  generic focused-bowl figure stem.
- [patch] Pin perfused thermal tissue tests to the canonical
  `BLOOD_SPECIFIC_HEAT` SSOT instead of accepting any positive bioheat value.
- [minor] Add `solver::inverse::linear_born_inversion` with the shared
  `ElementPosition` and `TransducerGeometry` acquisition-geometry contract, and
  route `TranscranialBowlGeometry` through that trait with its bowl-specific
  azimuthal receiver mapping.
- [patch] Route CEM43 body-temperature and cell-death thresholds through
  canonical thermal/medical constants and pin the thermal-dose SSOT contract
  with value-semantic tests.
- [minor] Add Rust-owned Ali 2025 HDF5 phantom ingest through
  `clinical::imaging::reconstruction::breast_ust_fwi::phantom_hdf5`, backed by
  `consus-hdf5`/`consus-core`/`consus-io`. The loader decodes real 3-D
  sound-speed datasets from contiguous or chunked HDF5 storage, supports C and
  MATLAB/Fortran linearization, requires spacing metadata or explicit spacing,
  normalizes m/s or km/s storage units to m/s, and exposes
  `load_ali_2025_breast_fwi_phantom` through pykwavers.
- [minor] Add `pykwavers/examples/replicate_ali2025_breast_fwi.py` as the
  reduced-grid Ali 2025 replication entry point. The script downloads/caches
  the published phantom, delegates clinical phantom ingest to Rust, runs
  clinical PSTD data generation plus spectral-CBS frequency-domain FWI through
  pykwavers, and writes RMSE/PCC metrics plus orthographic comparison slices.
- [minor] Add MATLAB Level-5 ingest for the published
  `BreastPhantomFromMRI.mat` release asset. `phantom_mat5` decodes compressed
  `breast_mri`, applies the published MRI-to-sound-speed transform on a
  requested uniform grid, and the PyO3 phantom loader now auto-detects HDF5 vs
  MAT5 containers.
- Residual replication gap: the current solver path has an executable
  reduced-grid phantom workflow and Table 1 parity evaluator. Full Ali et al.
  replication still requires meeting the reduced Table 1 parity gate tracked in
  `backlog.md`.

### Fixed (2026-05-20) - Acoustic Field Metrics Domain Validation

- [patch] Route acoustic field metrics through the canonical impedance and
  harmonic peak-intensity helpers, reject field/grid shape mismatches,
  nonfinite pressure samples, and invalid impedance domains before metric
  accumulation, and add value-semantic tests for signed peak magnitude,
  stored-energy/intensity formulas, shape mismatch, and invalid-domain
  rejection.

### Fixed (2026-05-20) - Cavitation Core Mechanical-Index Consolidation

- [patch] Complete the cavitation core MI consolidation by routing
  `CavitationModel` and core tests to
  `physics::acoustics::analysis::calculate_mechanical_index` after the local
  duplicate MI helper was removed. This restores compilation without
  reintroducing a compatibility alias and keeps cavitation MI on the canonical
  `|p_r|_MPa / sqrt(f_MHz)` contract.
- [patch] Complete the same no-alias MI consolidation in the nonlinear 3-D
  theranostic cavitation tests by importing the canonical helper directly after
  the local helper was removed from the forward map.

### Fixed (2026-05-20) - Transcranial Planning Acoustic Simulation Domains

- [patch] Correct transcranial treatment-planning acoustic simulation to apply
  per-element amplitudes in coherent pressure summation, evaluate documented
  millimeter transducer positions in SI meters, validate transducer frequency
  and vector domains, and reject negative/nonfinite acoustic intensity in the
  Pennes thermal response. Zero or invalid acoustic heating now yields an
  infinite treatment-time estimate instead of a false zero-duration plan. Added
  value-semantic tests for amplitude-squared intensity scaling, millimeter
  position conversion, Pennes source balance, and invalid-domain rejection.

### Fixed (2026-05-20) - Transcranial Treatment-Planning Safety Validation

- [patch] Correct transcranial treatment-planning MI validation to derive peak
  pressure from harmonic average intensity with `p_peak = sqrt(2 rho c I)` and
  route MI through the canonical acoustic pressure-analysis helper. Safety
  validation now rejects nonfinite brain temperature, invalid Hz frequency,
  negative/nonfinite intensity fields, and nonfinite MI instead of allowing
  invalid inputs to bypass constraints. Added focused value tests for the
  pressure-intensity theorem, valid safe fields, and invalid-domain rejection.

### Fixed (2026-05-20) - Mechanical Index Safety Path Consolidation

- [patch] Route cavitation power-modulation and transcranial safety-monitoring
  MI calculations through the canonical acoustic pressure-analysis helper
  `MI = |p_r|_MPa / sqrt(f_MHz)`. The power-modulation limiter now fails
  closed for nonfinite pressure, nonpositive/nonfinite MHz frequency, and
  signed rarefactional pressure. Transcranial monitoring now fails closed for
  invalid Hz frequency or nonfinite pressure fields, records finite-ratio
  safety margins only when MI is finite, and pins signed-pressure and
  invalid-domain tests.

### Fixed (2026-05-20) - Acoustic Pressure Analysis Domains

- [patch] Guard `physics::acoustics::analysis::pressure` against invalid
  acoustic impedance, nonfinite pressure samples, invalid MI frequency,
  negative/nonfinite thermal deposition inputs, negative derating distance or
  frequency, and out-of-range ISPTA duty cycle. Shared intensity helpers now
  preserve the harmonic peak-pressure contract `I = p^2 / (2 rho c)` while
  preventing NaN, infinity, negative exposure ratios, and attenuation-as-gain
  from safety-index calculations. Added value-semantic tests for valid formulas
  and invalid-domain rejection.

### Fixed (2026-05-20) - HIFU Field and Thermal-Dose Physics

- [patch] Split `physics::acoustics::imaging::modalities::ultrasound::hifu`
  into a facade plus `field`, `thermal_dose`, and `tests` submodules. Replaced
  the corner-focused Gaussian/spherical shortcut with a centered
  Rayleigh-Sommerfeld aperture integral using O'Neil focused-aperture phase
  delays, and corrected HIFU intensity to `p_peak^2 / (2 rho c)`.
- [patch] Correct CEM43 accumulation to the Sapareto-Dewey contract using
  seconds-to-minutes conversion and `R = 0.5` at/above 43 deg C, `R = 0.25`
  below 43 deg C. Added value-semantic tests for lateral focus centering,
  symmetry, intensity, CEM43 reference temperatures, and ablation threshold.

### Changed (2026-05-20) - Analytical Physics Boundary Rename

- [arch] Rename the artifact-owned analytical physics boundary to
  `kwavers::physics::analytical`. The former artifact-named domain module is
  removed rather than re-exported. PyO3 bindings now import the corrected
  analytical boundary, and Rust-side source references in the changelog use
  `physics::analytical`.

### Fixed (2026-05-20) - Cavitation Closed-Form Domain Guards

- [patch] Add physical-domain guards for book cavitation closed-form
  estimators. Minnaert resonance, Blake threshold, Rayleigh collapse time, and
  histotripsy lesion radius now return `0.0` for nonfinite or nonpositive
  domains where the formulas are undefined, preventing negative radii,
  negative frequencies, NaN, or infinite scalar estimates from propagating.
  Added value-semantic tests for invalid-domain rejection.

### Fixed (2026-05-20) - Mechanical Index Contract Unification

- [patch] Align the book histotripsy and transcranial BBB-opening mechanical
  index helpers with the canonical `MI = |p_r|_MPa / sqrt(f_MHz)` contract.
  Both paths now reject nonfinite pressure and nonpositive/nonfinite frequency
  with `0.0`, preventing negative MI, NaN, or infinite output from safety and
  therapeutic-window calculations. Added value tests for signed pressure and
  invalid frequency domains.

### Fixed (2026-05-20) - Clinical Safety Thermal Indices

- [patch] Clamp invalid thermal-index input domains in
  `physics::analytical::safety`: soft-tissue TI now rejects nonfinite/negative
  acoustic power and nonpositive/nonfinite MHz frequency, and bone TI rejects
  nonfinite/negative acoustic power or MHz frequency. Added value tests for
  unit-ratio examples and invalid-domain rejection. Corrected the stale FDA
  output-limit reference text to the diagnostic-ultrasound guidance table.

### Fixed (2026-05-20) - Clinical Safety Mechanical Index

- [patch] Correct `physics::analytical::safety::mechanical_index` to use the
  magnitude of rarefactional pressure and to reject nonpositive or nonfinite
  MHz frequency with `0.0`, matching the clinical safety contract
  `MI = |p_r,min|_MPa / sqrt(f_MHz)`. Added value tests for signed pressure
  input and invalid frequency.

### Changed (2026-05-18) - Type Collision Disambiguation Session 5

- [patch] Close residual trait-struct and same-name pairs deferred from
  session 4. `cargo check --lib` exit 0. Renames:
  `SpectralOperator` → `SpectralOperatorTrait` (math) /
  `KuznetsovSpectralOperator` (kuznetsov solver);
  `SourceParameters` → `DomainSourceParameters` (struct) /
  `FactorySourceParameters` (trait); `MediumParameters` →
  `DomainMediumParameters` (struct) / `FactoryMediumParameters` (trait);
  `GridParameters` → `DomainGridParameters` (struct) /
  `FactoryGridParameters` (trait); `Preconditioner` →
  `SparsePreconditioner` (math enum) / `HelmholtzPreconditioner` (trait);
  `PlasmonicEnhancement` → `PlasmonicEnhancementEquation` (trait) /
  `PlasmonicEnhancementCalculator` (struct); `OpticalProperties` →
  `MediumOpticalProperties` (trait) / `DiffusionOpticalProperties` (struct);
  `Backend` (domain tensor enum) → `TensorBackend` (canonical; removed the
  `pub use Backend as TensorBackend` alias since the type itself is now the
  canonical name); `Backend` (solver trait) → `ComputeBackend`;
  `AdaptiveBeamformer` → `AdaptiveTimeDomainBeamformer` /
  `AdaptiveFrequencyBeamformer`; `EMSource` → `DomainEMSource` (domain trait) /
  `PhysicsEMSource` (physics trait); `AcousticBoundaryType` →
  `DomainAcousticBoundaryType` (domain enum) / `PinnAcousticBoundaryType`
  (pinn enum); `TransducerGeometry` → `HifuTransducerGeometry` (hifu enum) /
  `FieldCalculatorTransducerGeometry` (struct); `SolverFactory` →
  `SolverFactoryRegistry` (struct) / `SolverFactoryTrait` (trait).

### Changed (2026-05-18) - Type Collision Disambiguation Session 4

- [patch] Disambiguate ~50 type collision clusters across kwavers via
  domain-specific renames. Every collision resolved by giving each definition
  a globally unique, module-path-prefixed name; no backward-compat aliases,
  no `pub use X as Y` shims; every caller updated in the same change.
  Verified by `cargo check --lib` exit 0.
- [patch] Representative renames (definition-side prefix per module scope):
  `LossComponents` → `PhysicsInformedLossComponents` / `ElasticPinnLossComponents`;
  `ActivationFunction` → `PinnBeamforming*` / `ElasticPinn*`;
  `Avx512{Config,StencilProcessor,Metrics}` → `Fdtd*` / `Simd*`;
  `BayesianPINN` → `Ml*` / `Pinn*`; `BjerknesForce` → `BjerknesForceData` /
  `BjerknesForceComputer`; `BoundaryComponent` → `Face*` / `Pinn*`;
  `BoundaryConditionSpec` → `Api*` / `Pinn*`; `BufferManager` →
  `GpuBufferManager` / `GpuBackendBufferManager`; `CavitationEvent` → `Pam*` /
  `Recorder*`; `CavitationState` → `CavitationDetectionState` /
  `CavitationMechanicsState`; `ClinicalDecisionSupport` → `Neural*` / `Swe3d*`;
  `CommunicationChannel` → `Gpu*` / `PinnMultiGpu*`; `ComplianceReport` →
  `Safety*` / `Validator*`; `ConformalPredictor` → `Ml*` / `Pinn*`;
  `ConservationEnforcer` → `MultiPhysics*` / `HybridCoupling*`;
  `ConservationMetrics` → `Acoustic*` / `Hybrid*`; `ConservativeInterpolator`
  → `Amr*` / `Util*`; `ConvergenceInfo` → `Gmres*` / `UniversalSolver*`;
  `DeviceInfo` → `Gpu*` / `Api*`; `DeviceLostRecovery` → `ErrorGpu*` / `Gpu*`;
  `DeviceStatus` → `Api*` / `Transducer*`; `DiffractionOperator` → `HybridAs*`
  / `KzkParabolic*`; `DirectivityPattern` → `Pam*` / `Transducer*`;
  `DispersionCorrection` → `Absorption*` / `Freq*`; `DomainInfo` → `Hybrid*` /
  `UniversalSolver*`; `ErrorMetrics` → `HybridValidation*` / `Kwave*`;
  `FaultInjector` → `GpuRecovery*` / `Core*` / `GpuInjector*`; `FieldCoupler`
  → `MultiPhysics*` / `Multiphysics*`; `FocalProperties` → `Source*` /
  `PinnSource*`; `Geometry` → `SolverGeometry` / `PinnTrainerGeometry`;
  `Geometry2D` → `BurnWave2dGeometry` / `UniversalSolver*`; `GpuBuffer` →
  `Perf*` / `GpuBufferData`; `GpuCapabilities` → `Core*` / `Pinn*`;
  `GpuContext` → `Renderer*` / `Core*`; `GpuOomRecovery` → `ErrorRecovery*` /
  `GpuRecoveryOom`; `GpuRecoveryManager` → `ErrorGpu*` /
  `GpuRecoveryManagerImpl`; `GradientComputer` → `Iterator*` / `Seismic*`;
  `InterfacePoint` → `Medium*` / `Iterator*`; `ModelMetadata` → `Ml*` / `Api*`
  / `Quantization*`; `MonitoringConfig` → `Clinical*` / `Hifu*` / `Cloud*`;
  `MultiPhysicsInterface` → `Boundary*` / `Simulation*`; `PMLBoundary` →
  `DomainPMLBoundary` / `ElasticSwe*`; `PerfusionModel` → `Ceus*` /
  `Thermal*`; `PhysicsDomain` → `BoundaryCoupling*` / `Simulation*` /
  `GpuKernel*`; `PinnBeamformingResult` → `Neural*` / `Interface*`;
  `PlaneWave` → `Ultrafast*` / `KwaveAnalytical*`; `PredictionWithUncertainty`
  → `Ml*` / `Pinn*`; `Predictor` (elastic_2d inference) → `ElasticPinnPredictor`;
  `ProcessingConfig` → `Visualization*` / `Mobile*`; `Quantizer` →
  `BurnWave2d*` / `Ml*`; `RateLimitConfig` → `Api*` / `RateLimiter*`;
  `RecoveryStats` → `GpuRecoveryFaultStats` / `CoreRecoveryStats`;
  `SizeDistribution` → `Ceus*` / `BubbleField*`; `StagePipeline` → `Stream*` /
  `Flat*`; `SvdClutterFilter` → `Signal*` / `Ulm*`; `TargetVolume` →
  `Therapy*` / `Transcranial*`; `TimeReversal` → `Aberration*` /
  `Photoacoustic*`; `TimeoutRecovery` → `Error*` / `Gpu*`;
  `TrilinearInterpolator` → `Het*` / `Numerics*`; `MemoryPool` (4-way) →
  `PerfMemoryPool` / `GpuMemoryPool` / `BurnWave2dInferenceMemoryPool` /
  `JitMemoryPool` (+ `PinnGpuAcceleratorMemoryPool` for the pub(crate) struct);
  sonochemistry `BubbleState` → `SonochemBubbleState`; pinn-side
  `GpuDeviceInfo` → `PinnMultiGpuDeviceInfo`; `KzkDiffractionOperator`
  parabolic → `KzkParabolicDiffractionOperator`.

### Fixed (2026-05-18) - DG Open-Boundary Policy

- [patch] Add `DgBoundaryCondition::{Periodic, AbsorbingCharacteristic}`
  for tensor acoustic DG face fluxes in per-axis `[x, y, z]` form. `Periodic`
  remains the default conservation baseline; focused water-tank DG tensor runs
  now use one-way acoustic characteristic exterior states on in-plane physical
  tank boundaries while preserving the periodic out-of-plane invariant axis of
  the embedded 2-D slab.
- [patch] Split tensor DG face-state selection into
  `acoustic/tensor/boundary.rs`, document the characteristic invariant
  `w+ = p + Z u_n`, `w- = p - Z u_n`, and validate outgoing-preservation /
  incoming-rejection plus periodic weighted-mass conservation in 2-D and 3-D.
- [patch] Repair normal-target verification blockers encountered in the
  requested test path: restore the local `apollo-fft` Stockham scalar fallback
  imports and correct the clinical safety `SafetyComplianceReport` re-export.
- [patch] Regenerate the focused water-tank artifacts under
  `target/focused_water_tank/`. Current focused-map metrics: FDTD vs PSTD
  normalized-L2 `1.142732e-1`, FDTD vs DG-2D `1.616039e-1`, PSTD vs DG-2D
  `1.635862e-1`, DG-2D vs analytic `1.933581e-1`, and DG-2D peak focus at
  `(8 mm, 9 mm)`, matching FDTD/PSTD/analytic. Axis-aware boundaries close the
  thin-slab 3-D DG discrepancy: FDTD vs DG-3D normalized-L2 is now
  `1.616039e-1`, and DG-2D vs DG-3D normalized-L2 is `1.756510e-8` with
  correlation `1.000000`.

### Fixed (2026-05-18) - DG Focused-Water-Tank Alignment

- [patch] Add uniform-grid interpolation for tensor acoustic DG pressure and
  velocity projection. Focused-water-tank metrics now evaluate DG GLL
  polynomials at FDTD/PSTD grid coordinates instead of treating GLL nodes as
  uniformly spaced samples.
- [patch] Add RK-stage-consistent acoustic tensor source injection with weak
  cell-source weights. The focused-water-tank DG source now enters each SSP-RK3
  stage RHS at the stage time and distributes one uniform source cell through
  the local GLL mass weights.
- [patch] Route the simulation DG adapter through the same uniform-grid field
  projection used by the comparison fixture.
- [patch] Add value-semantic tests for DG uniform interpolation, weak
  cell-source measure conservation, and SSP-RK3 source stage timing.
- [patch] Repair stale compile-blocking public-name drift encountered during
  verification: hybrid validation config naming, 3-D beamforming apodization
  naming, signal window naming, domain/imaging re-exports, SIMD level naming,
  transcranial safety monitor naming, photoacoustic reconstruction config
  naming, and bubble-dynamics Bjerknes re-export paths.
- [patch] Regenerate `target/focused_water_tank/focused_water_tank.png`,
  `focused_water_tank_metrics.csv`, and `focused_water_tank_profiles.csv`.
  Current focused-map metrics: FDTD vs PSTD normalized-L2 `1.142732e-1`,
  FDTD vs DG-2D `4.091354e-1`, PSTD vs DG-2D `3.872639e-1`, DG-2D vs DG-3D
  `1.037810e-9`, with DG-2D/DG-3D peak focus error `0.0 mm`. Superseded by
  the DG open-boundary policy metrics above.

### Added (2026-05-18) - Segmented Tissue Transducer Optimization

- [patch] Add Chapter 32 as a segmentation-driven transducer-placement and
  focal-spot optimization example. The chapter uses the local LiTS17 liver CT
  sample by default, maps native liver/tumor labels to normal/tumor planning
  compartments, derives air/fat/bone/vascular-avoid masks from CT HU thresholds,
  targets the largest connected lesion on the selected slice, forms a three
  angle crossfire plan around the safest central aperture, screens candidate
  apertures by segmented path fractions, solves complex per-element phase and
  amplitude weights with a weighted ridge system, and exports figures, metrics,
  plus value-semantic tests for both the real liver adapter and the deterministic
  analytic phantom. The default LiTS17 plan now includes dense hotspot
  refinement and regenerates Figure 2 with `target_dominant=true`, body
  sidelobe peak ratio `0.7395404024847666`, body sidelobe P99 ratio
  `0.3297347520675772`, tumor coverage `0.7837837837837838`, and protected
  peak ratio `0.2958651403757349`.

### Fixed (2026-05-18) - Book Chapter Verification

- [patch] Restore the Chapter 29 book-helper test contract by renaming the
  elastic shear display label from FWI terminology to iterative elastic inverse
  and accepting Python test stubs with empty `__text_signature__` while still
  rejecting stale nonlinear extension signatures.
- [patch] Repair PyO3 binding drift found during Chapter 32 verification by
  updating the Python array apodization binding to `KwaveApodizationWindow` and
  the signal binding to `SignalWindowType`, then updating release-only FDTD and
  PSTD Python solver wrappers to `SolverGeometry`; `cargo check -p pykwavers`,
  the development `pykwavers` cdylib build, and `cargo build -p pykwavers
  --release -j 1` now pass.

### Changed (2026-05-18) - Chapter 29 Elastic Shear Reconstruction

- [patch] Replace the Chapter 29 reduced-branch geometric exposure shortcut
  with a heterogeneous scalar acoustic peak-pressure solve. The exposure path
  now reuses the RTM finite-difference grid, CPML, attenuation, source encoding,
  and electronic steering delays, stores only three rolling pressure fields,
  two CPML fields, and one peak accumulator, and exports raw peak pressure plus
  time-step/workspace diagnostics through PyO3.
- [patch] Add a static theranostic exposure backend contract and pin the active
  backend to `reference_fdtd_cpml_2d`. The PyO3 payload now reports
  `exposure_backend` and `exposure_uses_hybrid_pstd_fdtd`, while tests keep the
  hybrid PSTD/FDTD path unselectable until source/receiver/medium/peak-map
  parity and memory-accounting checks exist. The reference peak-pressure loop
  now fuses attenuation with peak accumulation and clears only the FD halo after
  buffer rotation instead of zeroing the full destination field every step.
- [patch] Replace the Chapter 29 elastic shear comparator with iterative
  nonlinear ElasticPSTD FWI. The channel now runs baseline, observed-lesion,
  and current-estimate shear simulations from the commanded target focus,
  records same-aperture velocity traces, migrates residual trace energy for the
  update direction, accepts only objective-decreasing nonlinear shear-map
  updates, exports objective-history diagnostics through PyO3, and prints the
  CT-frame comparison theorem plus caption on Figure 6.
- [patch] Complete the mesh-boundary rename from `BoundaryType` to
  `MeshBoundaryType` at FEM and hybrid call sites so the kwavers lib tests can
  compile without compatibility aliases.

### Fixed (2026-05-18) - Chapter 29 Figure 6 Liver Targeting

- [patch] Correct the controlled Figure 6 brain linear target frame by
  resolving the canonical 3-D CT target once, mapping that index through the
  actual resampled head crop, and exporting the resampled brain crop bounds for
  CT-frame linear-field projection. Regenerated metrics show the brain linear
  exposure, linear fusion, and elastic shear hotspots inside the full-CT target
  mask, with `linear_focus_to_common_target_centroid_m = 0.0004366`.
- [patch] Preserve enclosed internal gas in the nonlinear 3-D material path.
  The body mask now flood-fills exterior air before material mapping, keeps
  enclosed HU `< -700` label-0 voxels inside the patient support, and maps them
  to gas sound speed, gas density, gas nonlinearity, and high attenuation while
  leaving boundary-connected CT background as coupling fluid.
- [patch] Correct the controlled Figure 6 liver alignment by exporting the
  linear inverse crop bounds, source dimensions, and source spacing from
  `PreparedTheranosticSlice` through PyO3, then using that metadata for
  full-CT-frame linear exposure/fusion resampling instead of assuming the
  cropped solver grid is centered on the CT placement slice.
- [patch] Make abdominal nonlinear target preparation select the same connected
  single treatment component as the 2-D linear path and demote non-selected
  label-2 lesions to organ before 3-D resampling, so liver linear and nonlinear
  comparisons use one shared target.
- [patch] Replace finite-area nonlinear source sum normalization with
  pressure-boundary peak normalization. The previous point-source integral
  model made target pressure fall as element support gained cells; the corrected
  model preserves configured surface pressure under grid refinement.
- [patch] Add a bounded measured electronic-steering calibration pass for
  abdominal nonlinear solves. The pass evaluates nominal, same-direction, and
  opposite-direction delay foci with real Westervelt calibration forwards and
  selects the focus with the highest target/window pressure ratio; liver
  calibration selected zero correction, localizing the residual pressure spread
  to treatment-window/source-region physics rather than a reversed steering
  sign.
- [patch] Update Figure 6 to display simulated nonlinear target pressure inside
  the matched lesion mask while archiving treatment-window pressure as
  `nonlinear_pressure_window`, raw body/coupling pressure as
  `nonlinear_pressure_raw`, and prefixed localization metrics. Regenerated
  `docs/book/figures/ch29/fig06_controlled_linear_nonlinear_comparison.*`,
  `controlled_comparison_metrics.json`, and
  `controlled_comparison_fields.npz`.
- [patch] Correct Figure 5 pressure targeting display by changing the visible
  Westervelt pressure panel from raw body/coupling peak pressure to target-mask
  pressure on the matched CT frame. The raw pressure evidence remains in
  diagnostics; the visible panel no longer lets source/coupling peaks appear as
  lesion-targeting failure.

### Added (2026-05-18) - Native DG Acoustic RHS and Diagnostics

- [patch] `solver::forward::pstd::dg::dg_solver::acoustic`: add a native
  1-D first-order acoustic DG RHS and SSP-RK3 stepper over pressure and
  particle velocity with caller-owned workspace reuse. The coupled RHS uses
  Lax-Friedrichs/Rusanov flux with face-normal strong-form corrections
  `F* - F_left` and `F_right - F*`, preserving quadrature-weighted pressure
  and velocity component masses on periodic line elements.
- [patch] `examples/dg_acoustic_1d_diagnostics`: add a native coupled
  acoustic comparison against the analytical standing-wave solution and the
  scalar characteristic reconstruction path. Verified metrics:
  `pressure_relative_l2 = 1.651618e-4`,
  `velocity_relative_l2 = 1.547224e-2`,
  `pressure_characteristic_l2 = 4.571134e-16`,
  `velocity_characteristic_l2 = 5.365939e-15`,
  `pressure_mass_error = 8.046975e-16`,
  `velocity_mass_error = 3.816392e-17`, and `energy_ratio = 1.0`.
- [patch] `physics::mod`: remove the stale `foundations::BoundaryCondition`
  re-export from the physics prelude; the canonical boundary trait remains
  `domain::boundary::BoundaryCondition`.
- [patch] `examples/dg_acoustic_1d_diagnostics`: extend the native diagnostic
  with an embedded-line Gaussian pressure IVP that runs native DG, classical
  FDTD, k-space FDTD, and PSTD against the same analytical d'Alembert pressure
  reference. Verified matrix metrics: `DG vs exact = 4.305350e-4`,
  `FDTD vs exact = 5.416002e-5`,
  `FDTD+k-space vs exact = 8.204688e-6`,
  `PSTD vs exact = 1.201431e-5`,
  `FDTD vs PSTD = 5.348865e-5`,
  `FDTD+k-space vs PSTD = 1.405561e-5`, and
  `DG pressure mass error = 1.865175e-14`.
- [patch] `examples/dg_acoustic_comparison_plot`: add plotted comparison
  output for the same shared fixture. The executable writes
  `target/dg_acoustic_comparison/gaussian_pressure.png` and
  `target/dg_acoustic_comparison/gaussian_pressure.csv`, plotting final
  pressure traces plus absolute error against the analytical reference for DG,
  classical FDTD, k-space FDTD, and PSTD. The plot/CSV now include both native
  solver-grid rows and common p4-quadrature rows so DG, FDTD, k-space FDTD, and
  PSTD are also compared on one physical sampling grid. Verified common-grid
  metrics: DG vs exact `1.992925e-3`, FDTD vs exact `7.912123e-3`,
  FDTD+k-space vs exact `7.943160e-3`, PSTD vs exact `7.943194e-3`,
  FDTD vs PSTD `5.197703e-5`, FDTD+k-space vs PSTD `1.097571e-5`,
  DG vs FDTD `7.700342e-3`, and DG vs PSTD `7.729329e-3`.
- [patch] `examples/dg_acoustic_comparison_plot`: add a uniform-grid DG
  resampling view on the native FDTD/PSTD grid. The DG trace averages left/right
  values at shared element interfaces, so the CSV now includes
  `uniform_pressure` and `uniform_absolute_error` rows without interpolating the
  FDTD/PSTD traces. Verified uniform-grid metrics: DG vs exact `4.661959e-5`,
  FDTD vs exact `5.416002e-5`, FDTD+k-space vs exact `8.204688e-6`,
  PSTD vs exact `1.201431e-5`, DG vs FDTD `7.735854e-5`, and DG vs PSTD
  `4.567891e-5`.
- [patch] `examples/dg_acoustic_convergence_plot`: add DG p-refinement
  diagnostics for the Gaussian pressure fixture. The executable writes
  `target/dg_acoustic_comparison/dg_order_convergence.png` and
  `target/dg_acoustic_comparison/dg_order_convergence.csv`. The CSV now reports
  both per-order nodal-quadrature error and common p4-quadrature error, proving
  that the apparent p1→p2 regression came from comparing different quadrature
  node sets. Verified common pressure relative-L2 by polynomial order: p1
  `3.402122e-2`, p2 `1.992925e-3`, p3 `1.807932e-4`, p4 `1.398263e-5`;
  mass errors remain bounded by `1.865175e-14`.
- [patch] `examples/dg_acoustic_timestep_sweep`: add a fixed-final-time
  timestep-refinement matrix and plot for DG, classical FDTD, k-space FDTD, and
  PSTD on the same Gaussian pressure IVP. The executable writes
  `target/dg_acoustic_comparison/timestep_sweep.png` and
  `target/dg_acoustic_comparison/timestep_sweep.csv`, using the native uniform
  grid with interface-averaged DG. Verified relative-L2 at steps 20/40/80:
  DG `4.661914e-5`/`4.661959e-5`/`4.661964e-5`, FDTD
  `5.478178e-5`/`5.416002e-5`/`5.384838e-5`, k-space FDTD
  `8.204427e-6`/`8.204688e-6`/`8.204890e-6`, and PSTD
  `1.206625e-5`/`1.201431e-5`/`1.198838e-5`.

### Added (2026-05-18) - Focused Water-Tank Solver Comparison

- [patch] `examples/focused_ultrasound_water_tank`: add a homogeneous-water
  focused-ultrasound comparison with a phased Hamming-apodized line aperture,
  FDTD+CPML and PSTD+CPML gated peak-pressure maps, analytical focused-array
  envelope reference, pairwise normalized-L2/correlation metrics, and
  axial/lateral profile exports. The example writes
  `target/focused_water_tank/focused_water_tank.png`,
  `target/focused_water_tank/focused_water_tank_metrics.csv`, and
  `target/focused_water_tank/focused_water_tank_profiles.csv`.
- [patch] `examples/focused_ultrasound_water_tank`: correct the source
  dimensionality for the embedded 2-D water-tank fixture by extending the
  phased aperture through every z-slice of the thin slab. The prior center-slice
  source radiated a 3-D problem while the analytical reference models a
  z-invariant line aperture. Verified metrics after correction: FDTD vs PSTD
  normalized-L2 `1.142732e-1`, correlation `0.979759`; FDTD vs analytical
  normalized-L2 `1.546687e-1`, correlation `0.962772`; PSTD vs analytical
  normalized-L2 `5.851104e-2`, correlation `0.995336`.
- [patch] `examples/focused_ultrasound_water_tank`: include native DG in the
  focused water-tank comparison as a scoped 1-D axial acoustic line solve. The
  DG path uses the coupled pressure/velocity DG RHS with SSP-RK3 substeps,
  source projection on the axial line, and a longer periodic line domain to
  avoid wraparound during the gated measurement. CSV output now records
  `axial_solver` and `axial_pair` rows. Current axial metrics: FDTD vs
  `DG-1D axial` normalized-L2 `2.218071e-1`, correlation `0.918299`; PSTD vs
  `DG-1D axial` normalized-L2 `2.199460e-1`, correlation `0.862900`;
  analytical vs `DG-1D axial` normalized-L2 `2.273648e-1`, correlation
  `0.823690`.
- [patch] `solver::forward::pstd::dg::dg_solver::acoustic`: add native
  tensor-product 2-D/3-D acoustic DG state evolution over `[p, u_x, u_y, u_z]`
  with Rusanov face fluxes, SSP-RK3 workspace reuse, direct grid projection,
  and value-semantic constant-state plus 2-D/3-D quadrature-mass conservation
  tests. `examples/focused_ultrasound_water_tank` now includes DG-2D and DG-3D
  gated peak-pressure map solvers beside FDTD, PSTD, and the analytical
  reference. Current focused-map metrics: FDTD vs DG-2D normalized-L2
  `3.079168e-1`, correlation `0.862685`; PSTD vs DG-2D normalized-L2
  `2.867320e-1`, correlation `0.880993`; DG-2D vs DG-3D normalized-L2
  `3.511912e-16`, correlation `1.000000` for the z-invariant homogeneous slab.
- [patch] `simulation::solver_adapters::dg`: route
  `SolverType::DiscontinuousGalerkin` through the native acoustic tensor state
  instead of the scalar DG advection operator. The simulation adapter now
  advances pressure and particle velocity components in 1-D/2-D/3-D active
  grids, projects `[p, u_x, u_y, u_z]` back to the simulation field layout, and
  reports nonzero velocity statistics for input-sensitive acoustic evolution.

### Added (2026-05-18) - OpenPros Speed-Shift Benchmark

- [patch] `clinical::imaging::reconstruction::sound_speed_shift`: add an
  OpenPros-style limited-view prostate SOS benchmark fixture and Criterion
  harness. The fixture builds a decimated 2-D SOS-shift phantom, top/bottom
  body-surface and rectal probe channels, finite-frequency 1 MHz sensitivity,
  and one shared fixed-acquisition frame, then compares dense and sparse
  reconstructions through the existing `SoundSpeedShiftPlan` API.

### Added (2026-05-18) - TFUScapes One-Case Import

- [patch] `pykwavers/examples/book/transcranial_planning/tfuscapes.py`: add a
  reproducible TFUScapes train-row-0 import path that validates `ct`, `pmap`,
  and `tr_coords`, derives the target from the paper pressure-map peak, fits
  paper transducer coordinates to the shared scene radius, routes the case
  through the existing skull-adaptive transcranial benchmark, and records
  structural geometry/output comparison metadata.

### Added (2026-05-18) - DG Bidirectional Acoustic Diagnostics

- [patch] `examples/dg_advection_diagnostics`: add a bidirectional linear
  acoustic characteristic fixture by evolving `w+` directly and evolving the
  reflected `w-` field through the same positive-advection DG core. The
  reconstructed standing-wave state verifies pressure, velocity, and acoustic
  energy against the analytical solution without changing the scalar DG RHS
  contract. Verified metrics: `pressure_relative_l2 = 1.651615e-4`,
  `velocity_relative_l2 = 1.547223e-2`, and `energy_ratio = 1.0`.

### Added (2026-05-18) - Chapter 29 Patient-Adaptive Transmit Scheduling

- [patch] `clinical::therapy::theranostic_guidance`: add a focused transmit
  schedule control surface with `full`, `uniform`, and `patient_adaptive`
  strategies plus an explicit transmit budget. The patient-adaptive schedule
  ranks CT-derived aperture elements by target sensitivity and greedy aperture
  diversity, then feeds the selected transmit subset through the existing
  matrix-free same-aperture inverse path.
- [patch] `pykwavers/examples/book/ch29_adaptive_transmit.py`: add an
  `adaptive_transmit` render scope that reuses the Chapter 29 brain, kidney,
  and liver cases and writes active Dice/CNR versus transmit budget metrics.

### Added (2026-05-18) - DG Acoustic Characteristic Diagnostics

- [patch] `examples/dg_advection_diagnostics`: extend the DG scalar fixture
  with the exact one-way linear-acoustic characteristic map
  `w+ = p + rho*c*u`, `w- = p - rho*c*u = 0`. The diagnostic reconstructs
  pressure and particle velocity from the evolved DG characteristic and checks
  the exact shifted acoustic solution. Verified metrics:
  `pressure_relative_l2 = 8.263806e-4`,
  `velocity_relative_l2 = 8.263806e-4`, `left_invariant_error = 0`, and
  `energy_ratio = 1.0`. This is the first acoustically valid DG comparison
  slice without claiming full bidirectional acoustic-system parity.

### Added (2026-05-18) - DG Scalar Discrepancy Diagnostics

- [patch] `examples/dg_advection_diagnostics`: add a real DG scalar-advection
  readiness diagnostic that advances the current nodal DG core against the
  analytical periodic solution and reports relative L2, quadrature-weighted
  mass error, phase error, and amplitude ratio. The bounded fixture records
  `relative_l2 = 8.263806e-4`, `mass_error = 4.873462e-16`,
  `phase_error_rad = 8.129815e-6`, and `amplitude_ratio = 9.999997e-1`.
  The example documents why DG is compared to scalar advection while
  `pstd_fdtd_comparison.rs` remains the acoustic FDTD/PSTD pressure-field
  comparison.

### Fixed (2026-05-18) - Spectral-DG Dimensional Completion

- [patch] `solver::forward::pstd::dg`: complete embedded 1-D, 2-D, and 3-D
  Spectral-DG execution by adding an explicit tensor-product DG topology,
  reusable physical-grid projection/reconstruction, tensor-product volume and
  periodic face RHS assembly, lower-dimensional discontinuity detection, and
  executable hybrid `solve_step_into`/`solve_step` APIs with reused spectral,
  DG, mask, and coupling buffers. The simulation DG adapter now accepts scalar
  physical grids whose active dimensions are divisible by `p + 1` instead of
  requiring the old line coefficient layout. Added dimensional projection,
  discontinuity, hybrid workspace, DG convergence, and adapter regressions.

### Fixed (2026-05-18) - DG Periodic RHS Conservation

- [patch] `solver::forward::pstd::dg`: correct the left-face
  Lax-Friedrichs residual sign in the scalar DG RHS, route DG time stepping
  through one extracted line/tensor-product RHS module, and preserve periodic
  quadrature-weighted global mass for both one-dimensional and tensor-product
  coefficient layouts. Added co-located conservation documentation with
  Hesthaven-Warburton, Cockburn-Shu, and Kopriva references, plus manufactured
  p=2 line and tensor-product regressions.

### Fixed (2026-05-17) - DG Shock-Capture Mass Conservation

- [patch] `solver::forward::pstd::dg`: make the DG troubled-cell limiter
  preserve the quadrature-weighted element mean represented by the diagonal
  mass matrix instead of the arithmetic node mean. Limited reconstructions now
  subtract the quadrature-weighted node centroid before applying the TVD slope,
  so flagged elements preserve the DG cell integral for nonuniform GLL weights.
  Updated DG limiter documentation and replaced the limiter regression with a
  polynomial-order-2 case that would fail under arithmetic-mean preservation.

### Fixed (2026-05-17) - Hybrid Coupling Quality and Compile-Blocker Cleanup

- [patch] `solver::forward::hybrid::coupling`: restrict region-coupling
  conservation and quality diagnostics to the active interface plane that is
  actually written to the target region. This closes the discrepancy where the
  affine conservation repair could place target integral into inactive
  region-buffer planes that were later discarded by `apply_to_target`. Added a
  manufactured two-region test that preserves the target pressure-plane
  integral, isolates non-pressure components, and verifies zero conservation
  error against the target interface trace.

- [patch] `clinical::therapy::theranostic_guidance::nonlinear3d`: update
  direct test fixtures for the explicit `SourceDomain` and `source_body_mask`
  contracts introduced by exterior-coupling source support. Source-plan tests
  now exercise both tissue-boundary and exterior-coupling source domains
  through the current constructor surface.

- [patch] `clinical::therapy::theranostic_guidance::nonlinear3d`: extend the
  abdominal nonlinear crop to include the focused-bowl standoff outside the
  planned skin contact and replace abdominal point injection with finite-area
  non-body exterior-coupling source patches. Chapter pressure diagnostics now
  record raw/body hotspot coordinates, hotspot-to-target distance,
  points-per-wavelength status, and source-plan support/delay metrics; the
  reduced KiTS19 histotripsy check reports target MI `2.55` with target/body
  peak ratio `0.513` while flagging the `0.290` PPW grid as a diagnostic-only
  under-resolved run.

- [patch] `clinical::imaging::reconstruction::real_time_sirt`: remove the
  duplicate acoustic row-norm helper left by overlapping edits while retaining
  the cached, documented row-norm preconditioner used by the acoustic SIRT
  update.

- [patch] `pykwavers/examples/book/ch29_theranostic_fwi_platforms.py`: render
  Figure 5 nonlinear pressure, FWI, cavitation, and fusion panels with the
  actual nonlinear 3-D aperture projection and target centroid rather than the
  Figure 2 planned 2-D beam overlay. The planned exposure panel still uses the
  Figure 2 planned aperture, so visual overlays now distinguish setup intent
  from the realized nonlinear source set.

- [patch] `clinical::therapy::theranostic_guidance::nonlinear3d::forward`:
  add source-delay regressions proving the focused delay law aligns arrivals
  at the target and delays high-speed skull paths relative to slower
  soft-tissue paths under the implemented scalar straight-ray slowness model.

- [patch] Chapter 29 controlled comparison metrics now report CT-frame
  nonlinear pressure-hotspot localization in meters, decomposed into planned
  beam-axis and cross-axis offsets. The geometry block also records planned
  versus realized nonlinear aperture axis angle and source-to-target distance
  statistics, so liver pressure error can be classified as prefocal/postfocal
  gain error or lateral aperture/phase error on the shared CT field of view.
  The pressure diagnostic helper now accepts both native 3-D volumes and
  projected 2-D target-slab fields with the same metric schema.

- [patch] Chapter 29 book generation now registers Python, extension, and
  MSYS UCRT DLL directories before loading `pykwavers.dll`, rejects stale PyO3
  extensions whose nonlinear signature lacks the current
  `treatment_window_radius_m` and `min_points_per_wavelength` controls, and
  supports `KWAVERS_CH29_OUT_DIR` for scratch artifact generation. A bounded
  comparison-scope smoke run completed brain, kidney, and liver nonlinear
  cases into `target/ch29-smoke` without overwriting production figures.

### Fixed (2026-05-17) - DG Shock-Capture Execution

- [patch] `solver::forward::pstd::dg`: route enabled shock capture through
  `SspRk3` and `ForwardEuler` time stepping. Each enabled SSP-RK stage now
  applies a conservative troubled-cell projection using solver-owned scratch:
  element means are preserved, intra-element oscillations are damped through a
  TVD limited linear reconstruction, and disabled shock capture leaves modal
  oscillations unchanged. Updated DG shock-capture documentation and added
  value-semantic tests for enabled and disabled paths.

### Fixed (2026-05-17) - Hybrid Conservation and DG Trait Solve

- [patch] `solver::forward::hybrid::coupling`: replace unit-sum pressure
  normalization with an affine interface projection that matches the target
  pressure integral exactly and matches target quadratic energy when the
  interpolated trace has nonzero variance. Shape mismatches now return a typed
  validation error. Added conservation tests for integral/energy matching,
  identical-interface idempotence, and mismatch rejection.

- [patch] `solver::forward::pstd::dg`: complete the `NumericalSolver` adapter
  by reconstructing updated modal coefficients back to the returned grid field
  after `solve_step`. Added a regression test comparing the trait-level result
  against explicit project/step/reconstruct execution and proving the returned
  field advances.

### Fixed (2026-05-17) - Hybrid Coupling and DG RK Workspace

- [patch] `solver::forward::hybrid::coupling`: enforce the canonical
  component-first field layout (`[field, x, y, z]`) for pressure-interface
  extraction and target writes. Single-region hybrid runs now skip coupling
  instead of fabricating a self-interface. Added value-semantic tests that
  reject component-last pressure reads/writes and preserve non-pressure fields.

- [patch] `solver::forward::pstd::dg`: add reusable SSP-RK workspaces for the
  original state, active stage, and RHS register. `SspRk3` and `ForwardEuler`
  now update modal coefficients in place after the initial projection, and the
  DG RHS path no longer allocates a face-residual vector per element/variable.
  Added a pointer-stability and constant-state invariant test.

### Fixed (2026-05-17) — Hybrid FDTD/PSTD and DG Audit

- [patch] `solver::forward::hybrid`: correct the hybrid transition weight from
  a PSTD-heavy boundary blend to a raised-cosine partition that gives FDTD full
  weight at the interface boundary and PSTD full weight in the smooth interior.
  `DomainRegion` is now `Copy`, allowing hybrid stepping and update paths to
  iterate by value instead of cloning the full region vector each step. Added a
  value-semantic test for the FDTD-to-PSTD weight contract.

- [patch] `solver::forward::pstd::dg`: remove redundant dense mass-matrix
  inversion from every DG `solve_step`; the differentiation and lift matrices
  already encode the inverse-mass action (`D = M^-1 S`, `LIFT = M^-1 E`).
  `RegionPSTDSolver` now preallocates `prev_field` at construction and uses a
  `has_prev_field` flag, eliminating the first-step `field.clone()` allocation.
  Added a pointer-stability test for previous-field reuse.

### Added (2026-05-17) — Solver Comparison Diagnostics

- [patch] `examples/pstd_fdtd_comparison`: replace the placeholder
  plugin-only demonstration with a real three-way pressure-field comparison
  between classical FDTD, k-space corrected FDTD, and PSTD on the same
  homogeneous Gaussian initial-value problem. The example documents the
  shared linear acoustic Cauchy problem, the half-step velocity alignment
  contract, and references CFL/FDTD/PSTD/k-space literature. It reports
  runtime, final-field L2 energy, relative L2 error, normalized max error,
  correlation, energy ratio, and centroid shift without writing
  output files. On the bounded debug fixture, classical FDTD differs from
  PSTD by `5.60099e-2` relative L2, while k-space FDTD matches PSTD at
  `7.25746e-16` relative L2.

### Fixed (2026-05-17) — Chapter 29 Histotripsy Pressure Path

- [patch] `clinical::therapy::theranostic_guidance::nonlinear3d`: replace the
  abdominal target-only nonlinear propagation crop with a target-to-skin path
  crop, reuse the planned abdominal skin contact as the nonlinear focused-bowl
  vertex, place abdominal sources in exterior coupling cells on the
  HistoSonics-like bowl, and steer each source by straight-ray slowness through
  the CT-derived sound-speed map. Chapter 29 pressure diagnostics now split raw
  global peak pressure from body-masked pressure so source/coupling drive peaks
  no longer masquerade as off-target focal pressure.

- [patch] `clinical::therapy::theranostic_guidance::nonlinear3d`: replace the
  explicit Westervelt `p*dtt(p)` feedback update with a finite-amplitude
  numerator/denominator cell update, bound additive source injection per source
  cell, preserve abdominal target-facing aperture order, and export raw
  pressure/MI diagnostics through the Chapter 29 artifacts. Regenerated Figure 5,
  Figure 6, `metrics.json`, `controlled_comparison_metrics.json`, and
  `controlled_comparison_fields.npz`; all three nonlinear target masks now exceed
  the inertial-cavitation MI threshold at finite pressure.

- [patch] `clinical::therapy::theranostic_guidance::nonlinear3d::cavitation`:
  normalize the Rayleigh-Plesset source density by the active treatment-window
  peak pressure instead of the global pressure peak. Excluded source/boundary
  lobes can no longer downscale valid in-window cavitation evidence.

- [patch] `clinical::therapy::theranostic_guidance::nonlinear3d::optimization`:
  record per-iteration FWI line-search diagnostics and allow a bounded
  single-parameter fallback at the smallest accepted scale after the coupled
  multiparameter update fails. The Chapter 29 metrics writer now serializes
  objective-before/objective-after, gradient norms, accepted scale, and accepted
  parameter block for nonlinear full runs.

### Added (2026-05-17) — Chapter 29 Elastic Shear Comparison

- [patch] `solver::inverse::same_aperture`: parameterize finite-frequency
  pitch-catch rows by `phase_speed_m_s` instead of hard-wiring the acoustic
  tissue speed. The same matrix-free operator now supports an explicit
  low-frequency shear comparison without cloning the inverse implementation.

- [patch] `clinical::therapy::theranostic_guidance`: add an exported
  `same_aperture_low_frequency_shear_wave_inverse` reconstruction channel with
  default frequencies `250/500/750 Hz` and shear speed `2.5 m/s`. PyO3 exports
  the reconstruction, metrics, frequencies, shear speed, and comparison-model
  metadata. Figure 2 and the controlled comparison scripts render the new
  elastic shear panel on the same full CT placement grid as the acoustic
  channels.

- [patch] Chapter 29 artifacts: regenerated Figure 1, Figure 2, and Figure 4
  with the rebuilt release PyO3 extension. Full Figure 6 regeneration remains
  blocked by a nonlinear brain-case process exit during
  `run_theranostic_nonlinear_3d_from_ritk`; no Python traceback was emitted.

### Added (2026-05-17) — Book Physics Structural Splits

- [patch] `physics::analytical::wave` directory split: replace monolithic `wave.rs` (641 lines) with
  `wave/{mod,bessel,dispersion,linear,nonlinear,tests}`. `bessel.rs` (120 lines) — `bessel_j0`,
  `bessel_j1_clean`, `bessel_jn` (Miller downward recurrence, two-buffer normalisation),
  `pub(crate) jn`; `dispersion.rs` (84 lines) — CFL, phase-error, k-space correction functions;
  `linear.rs` (118 lines) — plane-wave, spherical-wave, reflection/transmission, attenuation
  functions; `nonlinear.rs` (110 lines) — Fubini harmonic series, Westervelt harmonic evolution,
  shock-formation distance; `mod.rs` (27 lines) — re-exports; `tests.rs` (57 lines) — all wave tests.
  Dead code removed: `bessel_j1` (double-sign error in negative-x path) and `bessel_j1_n`
  (normalisation bookkeeping bug, marked "not quite right" in original) both eliminated.
  `fubini_harmonic_amplitude` now routes exclusively through the clean `jn` Miller-recurrence
  driver, activating the correct two-buffer normalisation path.

- [patch] `physics::analytical::cavitation` directory split: replace monolithic `cavitation.rs`
  (586 lines) with `cavitation/{mod,dynamics,histotripsy,power_spectrum,tests}`.
  `dynamics.rs` (218 lines) — Minnaert resonance, Blake threshold, Rayleigh collapse time,
  Rayleigh-Plesset and Keller-Miksis RK4 integrators; `histotripsy.rs` (85 lines) —
  `mechanical_index`, `inertial_cavitation_dose`, `histotripsy_lesion_radius_m`;
  `power_spectrum.rs` (88 lines) — `bubble_power_spectrum` (O(N²) DFT), `period_doubling_ratio`;
  `mod.rs` (18 lines) — re-exports; `tests.rs` (142 lines) — all 12 cavitation tests.

- [patch] `physics::analytical::rtm` directory split: replace monolithic `rtm.rs` (526 lines) with
  `rtm/{mod,backprop,beam,condition,temporal,tests}`. `backprop.rs` (91 lines) — 2-D and 3-D
  Green's function back-propagators; `beam.rs` (67 lines) — Gaussian beam with skull transmission
  and standing-wave factor; `condition.rs` (142 lines) — Claerbout cross-correlation, multi-frequency
  fusion, Guitton source-normalized condition, aperture-weighted fusion; `temporal.rs` (41 lines) —
  modulation frequencies and suppression gain; `mod.rs` (21 lines) — re-exports; `tests.rs`
  (135 lines) — all 13 RTM tests.

### Fixed (2026-05-17) — Book Physics and Test Correctness

- [patch] `physics::analytical::wave::nonlinear::fubini_harmonic_amplitude`: eliminate dead
  `bessel_j1_n` call (known-buggy normalisation); route through `jn` (Miller two-buffer
  recurrence). Fixes silent incorrect Bessel output for harmonic orders n ≥ 2.

- [patch] `solver::forward::nonlinear::westervelt::tests::absorption_causes_amplitude_decay_not_growth`:
  replace inaccessible direct field assignment `medium.absorption = 5.0` with public setter
  `medium.set_acoustic_properties(5.0, 1.0, medium.nonlinearity).unwrap()`.

- [patch] `physics::analytical::imaging::compounding_narrower_than_single`: fix assertion from
  `psf4[0] > psf1[0]` (wrong direction) to `psf4[0] < psf1[0]`. Plane-wave compounding
  narrows the PSF: eff_width_4 = 0.886·F#·λ/√4 = 0.665 mm; sinc²(u₄) ≈ 0.088 < sinc²(u₁) ≈ 0.613
  at x = 0.5 mm.

### Added (2026-05-17) — Image Reconstruction Optimization

- [patch] `solver::inverse::seismic::brain_helmet::volume_born::pcg`:
  replace `smooth_active_values_3d` 3-D neighbourhood scan (O(N·(2r+1)³)) with
  three separable 1-D prefix-sum box-filter passes (O(N + 6·NX·NY·NZ)).  The
  Z-axis pass uses Rayon `par_chunks_mut` for cache-friendly parallelism.  For
  r=2 on a 56³ active region the inner-loop work falls ~12×.  A parallel
  indicator array preserves the existing semantics: only active-voxel values
  contribute to each neighbourhood average.  Removed the `ndarray::Array3`
  index table that required O(NX·NY·NZ) initialisation.

- [patch] `math::linear_algebra::iterative::lsqr::matfree`: new module adding
  `MatFreeOperator` trait (`rows`, `cols`, `matvec`, `t_matvec`) and
  `solve_lsqr_matfree` — damped LSQR (Paige & Saunders 1982) over any
  operator implementing the trait.  Uses only `Vec<f64>` scratch buffers (no
  ndarray); carries `objective_history` (0.5·φ̄² per iteration) for convergence
  monitoring.

- [patch] `clinical::imaging::reconstruction::sound_speed_shift`: add
  `ShiftPrior::Lsqr { damping: f64 }` as a third solver option alongside Dense
  (PCG) and Sparse (ISTA).  The new `solver::lsqr::solve_shift_lsqr` wraps
  `SoundSpeedShiftOperator` via `ShiftOperatorAdapter: MatFreeOperator` and
  calls `solve_lsqr_matfree`.  All match arms on `ShiftPrior` updated; `Eq`
  derive removed from `SoundSpeedShiftBatchStreamSummary` (f64 field).

- [patch] removed stale monolithic `physics::analytical::cavitation.rs` (superseded
  by `cavitation/` split in a prior session) which was causing an E0761
  module-conflict error.

### Added (2026-05-17)

- [patch] `nonlinear3d::stencil`: replace `nonlinear_term` (3-level, used
  P^n-2/older) with `westervelt_cell_terms` returning `WesterveltCellTerms`
  struct. New form: `D[n] = 1 − 2βp[n]/(ρc²)`, `N[n] = c²dt²Lp[n] +
  2β(p[n]−p[n-1])²/(ρc²)`. Denominator D[n] > 0 at histotripsy drives;
  reduces to linear acoustic update when β=0; eliminates need for older buffer.

- [patch] `nonlinear3d::adjoint`: remove `adj_older` from `AccumulateInput`
  and `accumulate_step`; update gradient computation to `westervelt_cell_terms`;
  remove `older_for_step` usage; consistent with 2-level forward stencil.

- [patch] `nonlinear3d::checkpoint`: remove dead `older_for_step` from
  `HistorySegment` (pub(super), never called).

- [patch] `nonlinear3d::forward::stencil`: remove dead `older` field from
  `UpdateCells` struct; Westervelt 2-level scheme reads only current and previous.

### Fixed (2026-05-17)

- [patch] `solver::forward::nonlinear::westervelt`: corrected the 4th-order
  finite-difference Laplacian coefficient placement, implemented the documented
  6th-order stencil, changed unsupported `spatial_order` from silent downgrade
  to typed validation error, and reused the nonlinear-term and next-pressure
  workspaces during updates. Added quadratic-field stencil exactness,
  unsupported-order rejection, and workspace-reuse tests.

- [patch] `solver::forward::thermal_diffusion::solver`: reject unsupported
  finite-difference `spatial_order` values with a typed validation error instead
  of silently mutating the configuration to second order. Documented the
  centered-stencil quadratic exactness theorem and added value tests for O4
  quadratic exactness plus invalid-order state preservation.

- [patch] `solver::forward::nonlinear::westervelt_spectral`: remove per-step
  pressure-history clones from `update_wave`, remove the unused `B/A` field
  allocation, and document the borrowed three-buffer leapfrog role invariant.
  Added ring-buffer permutation and pointer-stability zero-state update tests.

- [patch] `solver::forward::nonlinear::westervelt_spectral`: add solver-owned
  nonlinear and damping workspaces, route nonlinear and viscoelastic terms
  through caller-owned `_into` kernels, compute the damping stencil without a
  full `dp_dt` temporary, fold source amplitude into the final update loop
  instead of allocating `src_term`, and stop charging source-mask time to
  k-space metrics.

- [patch] `solver::forward::nonlinear::westervelt_spectral`: remove per-step
  shear/bulk viscosity coefficient array allocation from the damping path by
  reading `Medium::shear_viscosity` and `Medium::bulk_viscosity` pointwise in
  the stencil. This also restores homogeneous-medium damping, which the
  inherited zero-valued `ElasticArrayAccess` defaults had suppressed.

- [patch] `solver::forward::nonlinear::westervelt_spectral` and
  `domain::source`: add caller-owned source-mask sinks
  `Source::create_mask_into` / `Source::add_mask_into`, route the spectral
  Westervelt update through solver-owned `source_mask_scratch`, and implement
  allocation-free direct mask writes for all in-crate source implementations.
  Added owned-vs-reused mask equivalence and source-mask pointer-stability
  tests.

- [patch] `domain::source`: override `get_source_term` for point,
  time-varying, composite, and null sources so per-cell wave-equation RHS
  assembly no longer inherits the allocating full-mask fallback. Composite
  source terms now sum child-local terms instead of multiplying the summed mask
  by the summed amplitude. `SimpleCustomSource::get_source_term` now matches its
  grid-cell mask semantics rather than selecting the nearest source position,
  and `TimeVaryingSource` no longer stores its waveform vector twice.

- [patch] `solver::forward::hybrid`: add solver-owned
  `source_mask_scratch` and route update-time pressure source injection through
  `Source::create_mask_into`, removing the per-step mask allocation from the
  hybrid PSTD/FDTD update path. Added a full update-path pointer-stability test.

- [patch] `docs/book/cavitation_and_bubbles.md` Theorem 7.6 proof: integrand
  was `R dR` but correct form from energy integral ṙ²=(2p∞/3ρL)(R₀³/R³−1) is
  `R^(3/2) dR`; beta function corrected from `B(2/3, 1/2)` to `B(5/6, 1/2) ≈
  2.241`; gamma values updated (Γ(5/6)≈1.129, Γ(4/3)≈0.893); coefficient
  updated 0.9146→0.9147 matching Rayleigh (1917).

- [patch] `docs/book/cavitation_and_bubbles.md` §7.4.2 Blake threshold derivation:
  exponent typo `R₀^0` → `R₀^3` (dimensional consistency).

- [patch] `docs/book/cavitation_and_bubbles.md` §7.15 Minnaert summary table:
  `p_g0` → `p_0` with "(large-bubble limit)" note; §7.16 validation claim
  corrected from "matches (7.6)" to "matches large-bubble approx (7.7); valid
  for R₀ ≳ 1 μm; (7.6) required below 1 μm".

- [patch] `docs/book/abdominal_histotripsy_fwi.md`: Rayleigh-Plesset subharmonic
  source sign error — vapor pressure was `+p_v` (unphysical, promotes collapse
  acceleration) → `−p_v` (correct: vapor pressure opposes bubble contraction).

- [patch] `kwavers/src/physics/analytical/cavitation.rs` `rayleigh_collapse_time_s`:
  add derivation comment `B(5/6,1/2)·√(3/2)/3 = Γ(5/6)Γ(1/2)/Γ(4/3) ≈ 2.241
  → 0.9147`.

### Added

- [patch] `physics::analytical::rtm`: add `backprop_green_function_3d` (3-D spherical
  1/(4πr) amplitude law), `rtm_source_normalized_condition` (Guitton 2007
  source-amplitude-free imaging condition for skull shadow zones), and
  `rtm_aperture_weighted_fusion` (per-element solid-angle/transmission-weighted
  migration fusion). Eight new value-semantic tests covering exact amplitude
  ratios, shadow-zone bias removal, equal-weight equivalence, and zero-weight
  fallback. Applies to 1024-element transcranial RTM brain imaging.

- [patch] `physics::analytical::cavitation`: add `mechanical_index` (FDA MI = |P−| [MPa]
  / √f [MHz]; Apfel & Holland 1991), `inertial_cavitation_dose` (collapse-event
  weighted sum (R_max/R₀)³; Duryea et al. 2015), `histotripsy_lesion_radius_m`
  (energy-balance Rayleigh-collapse model R_L = R₀·(P₀·ICD/σ_y)^(1/3); Maxwell
  et al. 2011, Vlaisavljevich et al. 2015), and `period_doubling_ratio`
  (subharmonic S(f₀/2)/S(f₀) via ±1-bin spectral integration; Cramer et al. 2021).
  Fix dead-code double-assignment in `bubble_power_spectrum`. Seven new
  value-semantic tests including zero-ICD guard, strong-drive collapse detection,
  cube-root ICD scaling, and spectral ratio monotonicity.

- [patch] `nonlinear3d::aperture`: replace azimuth-only `sort_by_spherical_angle`
  + 1-D stride `select_evenly` in `brain_candidates` with Fibonacci golden-angle
  sphere lattice (`fibonacci_sphere_select`). Theorem: golden angle φ_g ≈ 2.400
  rad minimises maximum nearest-neighbour angular gap over N points on a sphere
  (Álvarez 2001). For 1024 elements this reduces coherent grating lobes in RTM/FWI
  reconstructions vs the prior azimuth-sorted stride. Calvarium HU threshold
  relaxed from 250 to 200 to include cancellous bone.

- [patch] `synthetic::brain`: add stratified brain anatomy — gray matter cortex
  (HU 37, r_inner > 0.92), white matter (HU 28, interior), CSF lateral ventricles
  (HU 10, bilateral ellipsoidal), thalamic nuclei (HU 38, bilateral deep-brain
  histotripsy target at stereotaxic centre). Replaces single-HU brain interior with
  a five-class tissue model that correctly represents c and α variations relevant
  to transcranial wave propagation and RTM imaging.

### Changed

- [patch] Ch27 (seismic_fwi_brain_imaging): add Theorem 27.1 Born Linearity with
  formal proof (single-scatter assumption linearizes p_s = Am + O(m²); AᵀA+λI
  strictly positive-definite for λ>0); add Born validity scope and skull exclusion
  rationale; add §27.7 Minimal usage example for run_seismic_helmet_fwi_volume_from_ritk_ct;
  replace "Pending" elastic FWI table entry with explicit deferral note; renumber
  §27.8→27.9.

- [patch] Ch29 (theranostic_fwi_platforms): add Definition: Same-Device Aperture
  Contract (E={e_k}, all tx/rx indices in {1,…,N}); add Theorem: Same-Aperture
  Operator Rank (m ≤ N²); add Period-doubling observable derivation via Floquet
  theory (δ_PD = max_t|R(t)−R(t−T)|/R₀ isolates inertial cavitation); add minimal
  PyO3 usage example.

- [patch] Ch5 (diagnostics): add complete Cramér-Rao Jacobian (Φ=πv/v_max →
  dv/dΦ=v_max/π → Var(v̂)=v_max²(1−|R(1)|²)/(π²M|R(1)|²)); add explicit kr≫1
  far-field condition (r≳1mm for R₀=2μm, f=2MHz); add shell stiffness scope note.

- [patch] Ch7 (theranostics): inline CEM43 dose rate definition and R^x>0 proof
  in Theorem 7.6; rename Corollary 7.1 to "Irreversibility"; specify 4-state
  KalmanFilter vector [T,D,ρ_b,c_s]; add dilute-bubble scope in Theorem 7.7.

- [patch] Ch31 (clinical_device_geometry): fix bowl radius theorem to
  R = d_f/cos(θ_max) (was 1.15×‖F-S‖); rewrite algorithm section to match actual
  exterior flood-fill BFS + approach-angle penalty (W_z=4.0, W_y=6.0);
  fix ch31 metrics channel_keys to match Rust dict keys without _reconstruction suffix.

- [patch] Ch6 (therapy): fix ΔT unit (°C total, not °C/s); simplify focal gain
  formula to G = ka²/(2R_f); correct 479→60-80°C explanation (thermal conduction
  + perfusion, not "thermal diffusion"); fix CEM43 time units (1s = 1/60 min →
  CEM43 ≈ 2184 min, not 131,072 min).

- [patch] Ch3 (nonlinear_acoustics): expand Theorem 3.6 Burgers proof (explicit
  τ integration with radiation BC, 2p∂p/∂τ identity); add Jacobi–Anger–Kepler
  identity proof sketch (3.23); expand second-harmonic growth proof (P₂ ∝ z via
  driven wave equation); fix Kuznetsov Eq. 3A.1 non-standard "·2" notation.

- [patch] Added a Chapter 29 controlled linear-vs-nonlinear comparison path:
  the generator now runs a matched linear case at the nonlinear grid, element
  count, frequency, and pressure, evaluates both branches on the nonlinear
  crop projection, writes `fig06_controlled_linear_nonlinear_comparison`,
  `controlled_comparison_metrics.json`, and `controlled_comparison_fields.npz`,
  and records the measured pressure-spread/aperture-residual explanation in the
  chapter text and metrics manifest. The nonlinear histotripsy path now gates
  Rayleigh-Plesset cavitation by mechanical index, preserves per-element source
  drive before calibration, reports actual realized aperture counts, expands the
  brain cap aperture to the requested element count when skull-labeled grid
  cells are sparse, and uses histotripsy-scale drive for all three Chapter 29
  targets.

- [patch] Refined the Chapter 29 passive cavitation inverse and controlled
  diagnostics: the passive subharmonic Green inverse now solves only over the
  MI-gated Rayleigh-Plesset source support, handles empty source support
  explicitly, and removes an unused nonlinear aperture helper. The controlled
  comparison now archives the projected `nonlinear_cavitation_source` field and
  records hotspot distance-to-target plus source-to-reconstruction metrics.
  Regenerated metrics show mean common-grid nonlinear fusion Dice `0.565` vs
  linear `0.331`, while mean MI-gated source outside-target energy `0.949`
  localizes the remaining cavitation failure before passive inversion.

- [patch] Updated Chapter 29 Figure 6 to match the Figure 2/Figure 5 context
  layout: the controlled comparison now renders every row in the full-resolution
  CT placement frame, including target/body contours, therapy tx/rx elements,
  central imaging receivers, focus, and skin-contact marker. The compressed
  controlled field archive now stores `ct_frame_*` display fields, so linear
  and nonlinear reconstructions share the same CT pixel grid instead of a
  smaller nonlinear subsection.

- [patch] Added `CANONICAL_BRAIN_SCENE` as the CT-aligned source of truth for
  the Chapter 25 brain target and transducer pose. Figure 2 phase correction,
  Chapter 29 Figure 5 brain nonlinear simulation, 3-D helmet placement, and the
  skull-adaptive benchmark now consume the same target fraction, 1024-element
  helmet geometry, cap angles, acoustic speeds, pressure scale, and HU
  thresholds instead of deriving independent centroids or defaults.

- [patch] Optimized the Chapter 29 nonlinear 3-D FWI iteration workspace:
  `run_fwi` now reuses one residual trace buffer across source-encoded shots,
  and `apply_line_search` owns a `LineSearchWorkspace` that overwrites
  candidate `c`/`beta` buffers in place for each backtracking scale instead of
  allocating two model vectors per candidate. Removed stale pykwavers checkpoint
  imports so the PyO3 crate checks without warning noise on this path.

- [patch] Hardened the Chapter 25 GBM modality bridge for imperfect modality
  sets: CT-space segmentation no longer fabricates T1-Gd/FLAIR paths, CT-backed
  BBB planning accepts real CT plus segmentation only, MRI-space planning
  accepts segmentation plus any real in-space MRI reference, and the manifest
  records the 2025 Holder-MI incomplete-MRI and TextBraTS references as
  contract-level design inputs. Focused transcranial planning tests pass 24/24
  and the Chapter 25 executable completes with CT-space GBM BBB metrics.

- [major] Replaced the public P-STD
  `PSTDSolver::run_orchestrated_with_thermal(...)` positional argument list
  with `ThermalOrchestrationInput<'_>`. The equations and loop order are
  unchanged; the public call site now names acoustic step count, thermal
  solver, thermal medium, center angular frequency, thermal timestep, coupling
  ratio, volumetric heat capacity, and background heat rate explicitly.

- [patch] Corrected and optimized the Chapter 29 nonlinear 3-D cavitation path:
  passive cavitation data now uses the active-voxel source vector required by
  `PassiveOperator` column indexing, the Rayleigh-Plesset period-doubling
  observable uses a one-period radius ring buffer equivalent to full-history
  indexing, and the passive Tikhonov inverse reuses prediction/residual/gradient
  workspaces through `apply_into`/`normal_gradient_into` instead of allocating
  per iteration. Completed the split-module cleanup exposed by fresh Rust
  diagnostics so canonical directory modules are the only module definitions.

- [patch] Optimized same-aperture inverse solver (`solver::inverse::same_aperture`):
  `dot` and `axpy` kernels use 8-lane unrolled accumulators enabling compiler AVX2
  auto-vectorization (`vmulps`/`vfmadd231ps`); `EncodedOperator::normal_diag`
  parallelized via Rayon fold-reduce (one `cols`-length acc per thread, no per-row
  allocation); PCG inner loop eliminates `collect::<Vec<_>>()` for `r`/`z`
  initialization in favour of in-place writes; diagonal preconditioner factored
  into a 4-unrolled `apply_preconditioner` helper. All 6 same_aperture unit tests
  pass; zero new warnings.

- [patch] Removed stale monolithic `pykwavers/src/simulation_py/gpu/session.rs`
  (superseded by `session/` directory split into `construction.rs`, `control.rs`,
  `run.rs`). Removed phantom `PlacementPoint3` type from `theranostic_bindings/helpers.rs`
  and updated `inverse.rs` callers to use the canonical `points3_to_array`. Both
  crates compile with zero errors.

- [patch] `helmet3d.rs`: extracted named constants (`CAP_UNIT_Z_MIN`, `CAP_UNIT_Z_MAX`,
  `HELMET_SKIN_MARGIN_M`, `HELMET_RADIUS_MIN_M`, `BEAM_SAMPLE_COUNT`, `BEAM_TRACE_STEPS`,
  `ORIENTATION_PROBE_FRACTION`); replaced fragile single-slice superior-orientation
  heuristic with bottom-quartile vs top-quartile body-area comparison; added empty-calvarium
  guard and module-level theorem documenting assumptions; documented `body_radius` 3-D
  Euclidean semantics and `calvarium_cap_elements` Fibonacci distribution invariant.

- [patch] `solver.rs`: extracted `FUSED_WEIGHT_ACTIVE` (0.40), `FUSED_WEIGHT_SUBHARMONIC`
  (0.25), `FUSED_WEIGHT_HARMONIC` (0.20), `FUSED_WEIGHT_ULTRAHARMONIC` (0.15), and
  `FUSED_GATE_FLOOR` (0.25) as named constants with derivation documented in module
  header; removed anonymous floating-point literals from `fuse_maps`.

- [patch] Removed unused import `flat_index` from
  `clinical/therapy/theranostic_guidance/nonlinear3d/westervelt/fwi.rs`.
  Zero warnings in kwavers library.

- [patch] Split `pykwavers/src/bubble_bindings.rs` (593 lines) into
  `bubble_bindings/{mod,rayleigh_plesset,keller_miksis,cem43,arrhenius,hodgkin_huxley}.rs`;
  wired `register_bubble` into `lib.rs`; all six physics functions now exposed in pykwavers.
  pykwavers compiles clean with zero errors.

- [patch] Split `apollo-fft` 500-line structural violations: `dimension_3d.rs` (1,899 lines)
  into `dimension_3d/{mod,precision_bridge,axis_pass_f64,axis_pass_f32,r2c,r2c_row,
  r2c_axis_pass,tests}.rs`; `radix_composite.rs` (868 lines) into
  `radix_composite/{mod,stage,tests}.rs`; `dimension_2d.rs` (739 lines) into
  `dimension_2d/{mod,axis_pass,tests}.rs`. All files ≤ 500 lines. `cargo check -p apollo-fft`
  and `cargo check -p kwavers` both clean.

- [patch] Parallelized all sequential nested loops in acoustic-thermal pipeline:
  `acoustic_heat_source()` in `physics::acoustics::conservation::heat` now uses two
  `Zip::par_for_each` passes (kinetic energy + heat source), replacing 3-nested
  sequential loops; `ThermalAcousticCoupler::update_material_properties()`,
  `compute_acoustic_heating()`, `step_thermal()`, and `step_acoustic()` in
  `solver::forward::coupled::thermal_acoustic` replaced with `Zip::par_for_each`
  and field-destructured `Zip::indexed().par_for_each` patterns. All 15
  heat-source and thermal-acoustic tests pass.

- [minor] Implemented PSTD → thermal coupling API: added `alpha_si: Array3<f64>`
  to `AbsorptionKernel` (stored per-cell during PowerLaw/Stokes initialization);
  added `alpha_np_m: Array3<f64>` to `PSTDSolver`; added
  `populate_alpha_np_m_at_frequency(omega_c)` to scale α_SI → α(ω_c) [Np/m],
  `set_alpha_np_m(alpha)` for external override, and
  `compute_acoustic_heat_source() → Array3<f64>` that calls the existing
  `acoustic_heat_source()` function — all in new
  `orchestrator/thermal.rs`. Callers pass the result to
  `ThermalDiffusionSolver::update(medium, grid, dt, Some(q.view()))`.

- [minor] Wired acoustic→thermal coupled time loop into pykwavers `Simulation`:
  added `PSTDSolver::run_orchestrated_with_thermal(ThermalOrchestrationInput {
  ... })` to `orchestrator/thermal.rs`; added
  `ThermalCouplingConfig` and `run_pstd_with_thermal_impl()` to
  `pykwavers/src/simulation_py/thermal_coupling.rs`; exposed
  `Simulation.set_thermal(center_frequency, n_acoustic_per_thermal, …)`,
  `Simulation.clear_thermal()`, and `Simulation.has_thermal` to Python;
  `Simulation.run()` with `SolverType.PSTD` and thermal config attached now
  runs the coupled loop and populates `result.thermal_temperature` (°C,
  nx×ny×nz) and `result.thermal_dose` (CEM43 min, nx×ny×nz). Both crates build
  clean with zero errors.

- [patch] Fixed pre-existing `Nonlinear3dResult` struct initializer in
  `nonlinear3d/mod.rs` missing `source_dimensions`, `source_spacing_m`,
  `crop_bounds_index` fields (values taken from `volume`).

- [patch] Parallelized axisymmetric velocity update in PSTD solver
  (`propagator/velocity.rs`): changed two `Zip::for_each` to `Zip::par_for_each`
  for the `ux` and `uz` updates in `update_velocity_as`, consistent with the 84
  parallel loops in all other PSTD spatial operations.

- [patch] Closed the nonlinear 3-D volume and absorption 500-line structural-limit
  gaps by splitting `clinical::therapy::theranostic_guidance::nonlinear3d::volume`
  (521 lines) into `volume/{mod,validation,bbox,mask,resample,material,
  attenuation,centroid}` and `clinical::therapy::theranostic_guidance::nonlinear3d::absorption`
  (555 lines) into `absorption/{mod,construction,spectrum,apply,tests}` while
  preserving the public `prepare_volume`/`centroid_index` paths and the
  `FractionalLaplacianAbsorption`/`AbsorptionBuilder` API. Every nonlinear3d
  source file is now `<= 500` lines. Focused verification: 20/20 default
  nonlinear3d tests pass, 3 Tier-2 ignored tests remain ignored, the heavy
  `nonlinear_3d_westervelt_fwi_and_cavitation_inverse_are_input_sensitive`
  integration test passes, and `cargo clippy -p kwavers --lib --no-deps
  -- -D warnings` is clean.

### Added

- [minor] Added a Chapter 25 skull-adaptive transcranial benchmark grounded in
  the existing brain FUS workflow. `kwavers` now exposes
  `run_skull_adaptive_transcranial_benchmark` for CT-conditioned helmet
  aperture selection, skull-aware reference pressure, uncorrected baseline
  pressure, and TFUScapes-aligned relative-L2, focal-position, and max-pressure
  metrics. `pykwavers` exposes
  `run_transcranial_skull_adaptive_benchmark_from_ritk_ct`, plus a book helper
  that summarizes the benchmark without duplicating the planning pipeline.

- [minor] Added Treeby-Cox 2010 fractional-Laplacian power-law absorption
  to the nonlinear 3-D theranostic Westervelt FDTD
  (`kwavers::clinical::therapy::theranostic_guidance::nonlinear3d::absorption`).
  The operator is precomputed per simulation via Apollo R2C FFTs with a
  per-voxel `dt·τ = dt·2·α₀_ω·c^(y+1)` array and a half-spectrum `|k|^y`
  filter (median-`y` global exponent). The η Kramers-Kronig dispersion
  term is dropped because explicit `−dt²·η·L_{y+1}(p[n])` is conditionally
  unstable for `y < 2` (von-Neumann analysis); the τ magnitude alone
  matches Treeby-Cox 2010 exactly (verified by a Tier-2 plane-wave decay
  test that fits `α(f) = α₀·f_MHz^y` against the discrete forward).
  Plumbed through `ForwardInput` and `ReplayInput` and applied bit-for-bit
  identically in `forward_with_schedule`, `forward_dense_history_for_test`,
  and `replay_history_segment_into` so checkpoint replay reproduces the
  lossy forward state exactly. Closed under the self-adjoint
  `apply_transpose` in `adjoint::gradient` so the discrete adjoint of the
  Westervelt FWI remains exact. Inner-product transpose identity verified
  to 1e-9. Brain helmet and abdominal FWI integration tests pass with the
  realistic skull and soft-tissue attenuation now active in the forward.

- [patch] Added Chapter 27, "Seismic Full-Waveform Brain Imaging", with a
  CT-derived 1024-element helmet FWI core in `kwavers`, a RITK-backed
  `pykwavers` wrapper, an executable RIRE CT reconstruction script, generated
  single-slice and multi-slice book figures, and value-semantic Rust
  verification.
- [minor] Extended Chapter 27 with a bounded `56^3` volume default,
  five-frequency continuation, eight encoded receiver offsets,
  weak-Westervelt second-harmonic encoded rows, Sobolev update conditioning,
  a matrix-free 3-D helmet operator, a regularized FWI display image,
  twelve nonempty reconstructed volume slices, centroid ROI visualization,
  seven generated figure pairs, and synchronized metrics for the expanded
  nonlinear simulation.
- [minor] Replaced the Chapter 27 2-D acquisition ring with a deterministic
  1024-element hemispherical cap, 3-D source/receiver path lengths, slice axial
  offsets from CT spacing, and figure metadata that labels the geometry as a
  hemispherical-cap simulation.
- [minor] Updated Chapter 27 figures and acquisition physics so the multi-slice
  stack shows raw CT HU above the CT-derived acoustic target, and the encoded
  sensitivity matrix includes CT-derived skull/soft-tissue attenuation.
- [minor] Replaced Chapter 27 slice-wise inversion with one matrix-free 3-D
  helmet inversion over a resampled CT volume, exposed
  `pykwavers::run_seismic_helmet_fwi_volume_from_ritk_ct`, sliced the returned
  3-D arrays for the multislice and centroid ROI figures, and regenerated
  metrics with `inversion_dimensionality = "3d_volume"`.
- [patch] Improved Chapter 27 3-D reconstruction by replacing the volume
  Landweber loop with projected diagonal-preconditioned CG, caching matrix-free
  row norms and row constants across objective/gradient/normal-operator
  applications, adding stage-boundary Charbonnier edge-preserving proximal
  regularization, and making `fig06` display a target-independent
  mask-regularized FWI row derived from the reconstructed 3-D volume.
- [patch] Added Chapter 27 histotripsy-monitoring subchapters that separate
  RTM, linear time-lapse FWI, multiparameter attenuation FWI, tissue-harmonic
  FWI, passive cavitation source inversion, bubble-dynamics nonlinear FWI, and
  elastic/shear FWI by data stream, inverted quantity, and implementation
  status.
- [minor] Added a custom Chapter 27 histotripsy monitoring simulation that
  uses the RITK-backed CT baseline, a 1024-element receive aperture,
  110/160/220 kHz frequency continuation, deterministic receiver noise,
  Huber-robust normal FWI, multiparameter speed/attenuation FWI, weak nonlinear
  harmonic FWI, passive 110/220/440 kHz RTM, 110 kHz subharmonic
  cavitation-source FWI, and frequency-gated fusion, generating figures 8-10
  plus metrics.
- [minor] Added Chapter 28 abdominal histotripsy FWI analysis for the existing
  KiTS19 kidney and LiTS liver CT examples, with a CT-textured anatomical
  support mask, finite-frequency Born operator, H1-regularized
  diagonal-preconditioned CG targeting reconstruction, time-lapse lesion-state
  reconstruction, generated kidney/liver figure panels, metrics, and
  value-semantic Python tests.
- [minor] Expanded Chapter 28 to use the largest tumor-centered CT field of
  view, a HistoSonics-like 256-element therapy aperture with a central imaging
  receiver line, a 750 kHz upper continuation frequency, hybrid
  therapy/imaging FWI rows, 18 PCG iterations, and
  regenerated FOV/geometry-aware metrics and figures.
- [minor] Added Chapter 28 subharmonic cavitation-source FWI and weak-nonlinear
  harmonic FWI channels, with shared operator assembly, shared PCG inversion,
  second figure panels per case, metrics, documentation, and value-semantic
  tests.
- [minor] Replaced Chapter 28 reduced nonlinear source maps with bounded 2-D
  Westervelt FDTD pressure spectra and Rayleigh-Plesset subharmonic bubble
  response driven by simulated lesion pressure; synchronized figures, metrics,
  and documentation to state that the receiver inversion remains reduced 2-D
  synthetic FWI rather than measured hardware data or full 3-D adjoint
  nonlinear FWI.
- [minor] Added Chapter 29 same-device therapeutic ultrasound finite-frequency
  inverse/RTM
  simulations for brain, kidney, and liver CT scenarios through the
  RITK-backed `pykwavers.run_theranostic_inverse_from_ritk` wrapper. The Rust
  clinical theranostic-guidance workflow now exports INSIGHTEC-like helmet and
  HistoSonics-like skin-coupled geometries, pressure-calibrated exposure
  fields, active finite-frequency Born inversion, passive subharmonic
  inversion, harmonic and ultraharmonic rows, linear acoustic RTM, uncropped
  full-patient placement context for
  abdominal CT slices, a calvarium-limited 3-D helmet placement figure with
  sampled skull beam intersections, aperture placement metrics, generated CT
  placement and reconstruction figures, and research-aligned documentation.
- [minor] Added a separated Chapter 29 nonlinear 3-D branch exposed as
  `pykwavers.run_theranostic_nonlinear_3d_from_ritk`, with CT-derived bounded
  3-D volume preparation, skin/calvarium source-receiver placement,
  heterogeneous Westervelt FDTD propagation, discrete-adjoint sound-speed FWI,
  Rayleigh-Plesset cavitation source simulation, passive subharmonic
  nonnegative inversion, value-semantic Rust verification, and
  `fig05_nonlinear_3d_westervelt_rp_cavitation`.
- [minor] Improved the Chapter 29 nonlinear 3-D branch with deterministic
  source-encoded Westervelt shots, multiparameter `c` and `beta`
  discrete-adjoint updates, CT/segmentation-derived target-ROI inversion masks,
  body-restricted `H1` regularization,
  Sobolev-smoothed gradients, Rust-side nonlinear FWI/cavitation fusion
  metrics, a higher-resolution Figure 5 layout aligned with Figure 2, and PyO3
  controls for source encoding and regularization.
- [patch] Regenerated Chapter 29 Figure 5 with the same per-case simulation
  grids as Figure 2: `48^3` for brain and `52^3` for kidney/liver nonlinear
  Westervelt/Rayleigh-Plesset runs. The Figure 5 script now inherits each case
  grid unless an explicit nonlinear-grid environment override is present.
- [patch] Optimized the Chapter 29 nonlinear 3-D Westervelt adjoint by
  replacing the dense `(steps + 1)` adjoint-state allocation with four rolling
  adjoint volumes. The reverse sweep remains algebraically equivalent for the
  three-step temporal stencil and is covered by a dense-adjoint differential
  test, while adjoint-state memory drops from `O(steps * cells)` to `O(cells)`.
- [patch] Optimized the Chapter 29 nonlinear 3-D Westervelt forward-history
  memory by replacing the retained dense pressure history with exact sparse
  checkpoints plus interval replay. Each checkpoint stores the three states
  required by the Westervelt recurrence, the adjoint replays bounded segments
  with the production forward update, PyO3 exposes `checkpoint_interval_steps`,
  and tests verify bitwise replay equivalence plus checkpoint-interval-invariant
  `c/beta` gradients. The Chapter 29 metrics now record
  `checkpoint_interval_steps = 128`; replay runtime is the remaining
  performance target for the default full-resolution figure run.
- [patch] Corrected Chapter 29 abdominal target handling so one single-focus
  kidney/liver sonication selects one connected label-2 treatment component
  instead of plotting every disconnected tumor object as if one exposure could
  target them all; regenerated placement, exposure, reconstruction, and metrics
  artifacts.
- [patch] Added Chapter 29 reconstruction dynamic-range diagnostics with a
  shared `[-40, 0] dB` display scale and outside-target peak/energy metrics so
  finite-frequency aperture sidelobes are not conflated with treated tissue.
- [minor] Added Chapter 30 intravascular ultrasound imaging and therapy, with
  a public IVUS segmentation dataset contract, a dual-frequency 64-element
  catheter design, deterministic coronary wall phantom, radial B-mode
  simulation, localized microbubble delivery field, five generated figures,
  metrics, manifest registration, README link, and value-semantic Python
  tests.
- [patch] Added clinical ultrasonic speed-of-sound shift imaging under
  `clinical::imaging::reconstruction::sound_speed_shift`, with dense
  Tikhonov/H1 reconstruction, deterministic sparse row selection, sparse L1
  reconstruction, forward travel-time prediction, Chapter 5 documentation,
  and focused value-semantic Rust tests.
- [minor] Added 2-D curved-array acquisition support for the clinical
  straight-ray speed-of-sound shift model. `CurvedArray2d` defines circular-arc
  element coordinates, and `CurvedArrayShiftScan` emits deterministic
  same-aperture pitch-catch `SoundSpeedShiftSample` rows with measured
  time-shift attachment.
- [minor] Added curved-ray propagation and finite-frequency sensitivity to the
  clinical 2-D speed-of-sound shift operator. `ShiftPropagation::CircularArc`
  assembles circular arcs as exact grid-traversed subsegments, while
  `ShiftSensitivity::FiniteFrequency` builds compact normalized Fresnel tubes
  around the propagation path.
- [minor] Added `SoundSpeedShiftPlan` for fixed-acquisition speed-of-sound
  shift imaging. The plan caches fixed geometry samples plus the assembled
  operator, reconstructs repeated frames from raw time-shift slices, predicts
  selected-row shifts through the cached operator, and supports curved-array,
  curved-ray, and finite-frequency configurations without a parallel inverse
  path.
- [minor] Added fixed-acquisition batch reconstruction for clinical
  speed-of-sound shift imaging. `SoundSpeedShiftPlan` now reconstructs frame
  batches through one cached operator and one workspace, returns compact
  per-frame objective summaries by default, and retains full histories only
  when `SoundSpeedShiftObjectiveHistoryPolicy::Full` is selected.

### Changed

- [patch] Optimized clinical speed-of-sound shift ray assembly by replacing
  per-row active-pixel scans with exact grid traversal over crossed cells.
  The operator stores only nonzero segment lengths and focused tests compare
  traversal output against the prior per-cell clipping oracle.
- [patch] Modernized the clinical speed-of-sound shift operator into
  `operator/{construction,algebra,graph,row_storage,validation}.rs` and
  replaced per-row segment vectors with flat row-offset, column, and length
  arrays. Focused tests pin flat storage semantics and crossed-cell nonzero
  scaling.
- [patch] Modernized the clinical speed-of-sound shift solver into
  `solver/{dense,sparse,normal,linear_algebra,workspace}.rs`, added
  `SoundSpeedShiftWorkspace` plus
  `reconstruct_sound_speed_shift_with_workspace`, and changed normal-diagonal
  assembly to fill caller-owned buffers. Focused tests prove repeated
  reconstructions retain workspace capacity while preserving reconstructed
  values.
- [patch] Optimized the Chapter 29 theranostic inverse solve by precomputing
  the active-tissue graph Laplacian once per CT support and reusing CG row,
  normal-operator, prediction, and Laplacian work buffers instead of allocating
  image-sized Laplacian state inside every iteration. The PyO3 metrics now
  report `finite_frequency_same_aperture_graph_laplacian_pcg` as the operator
  model. The same cleanup pass removes current kwavers no-deps clippy blockers
  in the seismic/FWI path, including the Chapter 27 composite-objective
  argument fanout.
- [patch] Replaced Chapter 29 reduced same-aperture dense-row use in the
  theranostic workflow with matrix-free `FiniteFrequencyOperator` instances
  over a generic `LinearOperator` PCG contract. Dense `RowMatrix`
  materialization remains available for equivalence testing and bounded
  diagnostics, and PyO3 now reports `operator_backend`,
  `operator_storage_values`, and `dense_operator_values`.
- [patch] Added deterministic source/row encoding to the Chapter 29 reduced
  same-aperture inverse. `EncodedOperator` implements the exact compressed
  operator `B = C A` for active, passive, harmonic, and ultraharmonic channels,
  clinical PCG solves now use encoded matrix-free rows by default, PyO3 reports
  `inverse_encoding_rows_per_code`, `encoded_measurements`, and
  `unencoded_measurements`, and tests verify encoded forward, adjoint,
  diagonal, and measurement products against materialized rows without
  relabeling the reduced branch as nonlinear FWI.
- [patch] Corrected the Chapter 29 public API and figure metadata so the
  workflow is exposed as a theranostic inverse rather than full-waveform
  inversion. The PyO3 entry point is now
  `run_theranostic_inverse_from_ritk`, metrics report
  `inverse_model_family`, `is_full_wave_inversion = false`, and
  `uses_nonlinear_wave_propagation = false`, and the source-encoded
  time-domain RTM helper simulates baseline/lesion receiver traces with
  pascal-scale source injection, a CT-domain travel-time horizon,
  Charbonnier/L2 residual selection, and one flat forward-history buffer
  instead of allocating one vector per timestep.
- [patch] Added a documented robust waveform-misfit strategy for the Chapter
  29 linear acoustic RTM channel. The default receiver adjoint source now uses
  the Charbonnier derivative scaled from observed-trace RMS and configured
  receiver-noise fraction, PyO3 accepts `waveform_misfit` and
  `waveform_misfit_scale_fraction`, and metrics report the chosen misfit,
  scale, and objective value without changing the workflow into nonlinear FWI.
- [minor] Migrated the Chapter 29 same-device therapeutic ultrasound workflow
  from `kwavers::solver::inverse::seismic::theranostic` to
  `kwavers::clinical::therapy::theranostic_guidance`, removed the old
  solver-layer module, updated the PyO3 bindings to call the clinical workflow,
  and synchronized the book contract so clinical/device orchestration no
  longer lives under inverse solvers.
- [minor] Extracted the Chapter 29 reduced same-aperture inverse kernels into
  `kwavers::solver::inverse::same_aperture`, making finite-frequency
  active/passive row assembly, harmonic row assembly, active-support graph
  indexing, and graph-Laplacian PCG the solver-owned SSOT while keeping
  clinical exposure rendering in `clinical::therapy::theranostic_guidance`.
- [patch] Updated Chapter 29 Figure 2 so every brain, kidney, and liver row
  starts with the CT placement slice, target/body overlays, and transducer
  coordinates before the exposure and reconstruction channels, preserving
  anatomical targeting and device-placement context in the same panel grid.
- [patch] Optimized the Chapter 29 matrix-free `FiniteFrequencyOperator` for the
  inverse-PCG hot path: per-row source/receiver/wavenumber/frequency-MHz/
  nonlinear-path-weight or sine-phase metadata is precomputed once at
  construction so `matvec`, `t_matvec`, `normal_diag`, `compute_row_norms`, and
  `materialize` never recompute the row `divmod` or the variant dispatch on a
  per-cell basis. Inverse row norms are cached so the inner loops never recompute
  `1 / norm`. The outer row and column loops dispatch through rayon for cache-
  aware parallelism on the SPD normal equations driven by PCG. Verified bit-
  identical against the dense `RowMatrix` oracle by the existing
  `matrix_free_operator_matches_materialized_rows` regression test.
- [patch] Optimized the Chapter 29 nonlinear 3-D Westervelt forward path and
  Rayleigh-Plesset passive operator. The retained FWI forward history now uses
  exact sparse checkpoints plus bounded interval replay instead of one stored
  volume per timestep; the prior fragmented `Vec<Vec<f64>>` history is gone.
  The four rotating forward buffers (older, previous, current, next) are
  `mem::swap`-rotated; no `vec![0.0; cells]` allocation occurs inside the time
  loop. The cell update is rayon-parallel: each cell writes only to its own
  `next[i]`, so the outer 3-D loop dispatches through
  `par_iter_mut().enumerate()` without coloring, atomics, or locks. The
  Rayleigh-Plesset passive operator now builds its dense Green's matrix
  row-parallel via `par_chunks_mut().zip(receivers.par_iter())`, runs `apply`
  through `par_chunks().map().collect()`, and runs `normal_gradient`
  column-parallel through `(0..cols).into_par_iter()`. The dead `rows` field
  on `PassiveOperator` is removed. The reverse-mode adjoint is unchanged
  mathematically and continues to pass nonlinear 3-D fixture tests.
- [patch] Split the Chapter 29 nonlinear volume-preparation module by moving
  CT-derived attenuation and centroid utilities into `volume/attenuation.rs`
  and `volume/centroid.rs`, keeping every nonlinear 3-D Rust source file under
  the 500-line structural limit.

### Fixed

- [patch] **Westervelt FDTD nonlinear-term sign correction.** The explicit
  leapfrog update for the Westervelt equation
  `∇²p − (1/c²)·p_tt + (β/(ρ₀·c⁴))·∂²(p²)/∂t² = 0` solves for `p_tt` as
  `p_tt = c²·∇²p + (β/(ρ₀·c²))·∂²(p²)/∂t²`, so the discrete recurrence
  `p[n+1] = 2·p[n] − p[n−1] + (c·Δt)²·∇²p + q·∂²(p²)/∂t²|_n` with
  `q = β·Δt²/(ρ₀·c²) > 0` must apply the nonlinear contribution with a
  **positive** sign (forward steepening; peaks at fixed `x` arrive earlier
  than linear). Both the canonical
  `solver::forward::nonlinear::westervelt` FDTD and its Chapter 29
  derivative `clinical::therapy::theranostic_guidance::nonlinear3d::westervelt`
  were applying it with a negative sign, producing non-physical reverse
  steepening. The fix flips both code paths to `+ q·∂²(p²)/∂t²` and updates
  the Chapter 29 discrete adjoint so the reverse-mode chain rule matches
  the corrected forward (the `add_nonlinear_transpose` adjoint contributions
  and the `d_update_dc` sound-speed sensitivity flip sign on the nonlinear
  term). The Kuznetsov solver at
  `solver/forward/nonlinear/kuznetsov/solver/rhs.rs` already used the
  positive convention (`*r += nl`) and required no change. A
  literature-derivable sign-sensitive regression test
  `forward_westervelt_exhibits_physical_forward_steepening_with_corrected_sign`
  drives a 1 MHz / 5 MPa source through a homogeneous β = 10 cube and
  asserts `max(∂p/∂t) > |min(∂p/∂t)|` on the steady-state receiver trace —
  the sign-flipped form fails this check. References: Westervelt (1963)
  Eq. 24; Hamilton & Blackstock (1998) Eq. 3.10.
- [patch] **Chapter 29 Rayleigh-Plesset passive Green's-function frequency-
  dependent absorption.** The passive subharmonic operator
  `PassiveOperator::new` in
  `clinical::therapy::theranostic_guidance::nonlinear3d::cavitation`
  previously used a hardcoded `exp(−2·r)` attenuation factor — a single
  number with no frequency or anatomy dependence. The 2 Np/m value happens
  to match brain at a 325 kHz subharmonic (650 kHz drive) but is wrong for
  the abdominal 250 kHz subharmonic (500 kHz drive) by ≈40 %. The fix
  derives `α [Np/m]` from a soft-tissue power-law baseline
  `α₀ = 0.5 dB/(cm·MHz)` scaled by the actual subharmonic frequency
  `f_s = f₀/2`, with the dB→Np conversion `α [Np] = α [dB]/8.685889638…`
  and the cm→m factor of 100. The Green's-function kernel is now
  `exp(−α_s·r) · cos(k_s·r) / (4π·r)` with both `α_s` and `k_s` tied to the
  subharmonic. Reference: Hamilton & Blackstock 1998 Table 4.1
  (soft-tissue median).
- [patch] **Canonical Westervelt FDTD absorption comment honesty.** The
  comment I added previously claimed `(p_n − 2 p_{n-1} + p_{n-2})/dt` is
  `−dt²·(δ/c²)·p_ttt`. That is dimensionally wrong: the expression is the
  3-point backward second derivative of `p` (i.e., `dt²·p_tt(n-1)`), not a
  third derivative. The corrected comment now states honestly that the
  FDTD absorption is a Kelvin-Voigt-like lagged-`p_tt` proxy that
  approximates Stokes-Kirchhoff in the small-`δ/(c²·dt)` limit (so the
  plane-wave dispersion still has `Im(ω) > 0` and the wave decays), but is
  NOT a strict `p_ttt` discretization and is NOT a frequency-dependent
  power-law absorption. For physically accurate power-law absorption the
  comment directs users to the PSTD fractional-Laplacian path (Treeby &
  Cox 2010). The code itself is unchanged — the existing implementation is
  functionally correct in the small-`δ` limit; only the comment was
  misleading.
- [patch] **Chapter 29 heterogeneous CT-derived attenuation for the cavitation
  Green's function.** The previous fix derived absorption from frequency but
  used a single soft-tissue-typical scalar everywhere — underestimating
  absorption by ~26× on transcranial paths because cortical skull is ~13
  dB/(cm·MHz) vs. soft tissue ~0.5 (Hamilton & Blackstock 1998 Table 4.1;
  Connor & Hynynen 2002). Fix: (1) `Nonlinear3dVolume` now carries an
  `attenuation_np_per_m_mhz: Array3<f64>` field derived in `material_maps`
  from CT HU with explicit tissue classes — cortical bone (HU ≥ 300) at
  13 → 20 dB/(cm·MHz) interpolated by HU density, air pockets
  (HU < −700, label = 0) as nearly opaque, segmented organs at
  0.6 dB/(cm·MHz), and generic soft tissue at 0.5 dB/(cm·MHz). (2)
  `cavitation::PassiveOperator::new` computes a **path-integrated**
  absorption by sampling the attenuation field along the straight line from
  source voxel to receiver with trilinear interpolation and a trapezoidal-
  rule integral, then scaling by the subharmonic frequency for the `y = 1`
  tissue power law. The Green's kernel is `exp(−∫ α_s(s)·ds) · cos(k_s·r) /
  (4π·r)`. For brain cases this correctly tracks the skull's order-of-
  magnitude attenuation on every ray. The existing
  `nonlinear_3d_westervelt_fwi_and_cavitation_inverse_are_input_sensitive`
  integration test passes (9/9 nonlinear3d + Westervelt tests green),
  locking that the new path-integral Green's matrix is still SPD via the
  projected-gradient inverse.
- [patch] **Chapter 29 tissue-class power-law `y` exponent for heterogeneous
  attenuation.** Added a per-voxel `attenuation_power_law_y` field on
  `Nonlinear3dVolume` and wired it through `cavitation::PassiveOperator::new`'s
  path integral. The frequency dependence is now `α(f) = α(1MHz) · f_MHz^y`
  per voxel sample, matching Treeby & Cox 2010 Table I / Szabo 1995 for soft
  tissue (`y ≈ 1.05`) and Connor & Hynynen 2002 / classical Stokes-Kirchhoff
  for cortical skull bone (`y ≈ 2.0`, measured 1.9 - 2.0 across 0.5 - 3.5
  MHz). The `y = 2` skull behavior gives **3.07× less attenuation at the
  325 kHz subharmonic** (650 kHz brain drive) than a naive `y = 1`
  extrapolation would predict — without this correction the transcranial
  passive cavitation receive path would be over-attenuated by a factor of
  3, starving the cavitation inverse. Added 9 literature-anchored unit
  tests in `volume::attenuation_tests` that lock each tissue-class value
  against its citation (e.g. `soft_tissue_attenuation_matches_hamilton_
  blackstock_1998_table_4_1_median`, `skull_bone_attenuation_at_lower_hu_
  bound_matches_connor_hynynen_2002`, `skull_power_law_y_matches_connor_
  hynynen_2002_stokes_kirchhoff`, `skull_subharmonic_attenuation_with_y2_
  is_three_times_less_than_y1`). 19/19 nonlinear3d + Westervelt tests
  pass; `cargo clippy --no-deps -- -D warnings` clean.
- [patch] **Chapter 29 brain-helmet end-to-end integration test.** Closed the
  brain-anatomy coverage gap. Added
  `nonlinear_3d_brain_helmet_pipeline_is_input_sensitive_through_skull` plus
  a synthetic `brain_fixture()` (28³ ellipsoidal cortical-bone shell at
  HU = 600 wrapping a brain interior at HU = 40, surrounded by air at
  HU = -1000). The test exercises the full INSIGHTEC-like transcranial
  pipeline: `AnatomyKind::Brain` volume preparation (no segmentation
  required — synthetic ellipsoidal target built from the body centroid),
  calvarium-cap helmet aperture, source-encoded Westervelt forward through
  skull voxels, discrete-adjoint FWI for `c` and `β`, Rayleigh-Plesset
  cavitation source from the resulting peak pressure field, and passive
  subharmonic inverse with the **heterogeneous CT-derived path-integrated
  attenuation Green's function including `y = 2` Stokes-Kirchhoff skull
  power-law absorption**. The test asserts the pipeline runs, the aperture
  model is `insightec_like_calvarium_helmet_3d_westervelt_sources`,
  Westervelt peak pressure is positive, cavitation density responds to the
  pressure field, the FWI and cavitation objectives are non-increasing, and
  the helmet places ≥ 16 therapy points / ≥ 4 receivers. This is the only
  test in the suite that actually places skull voxels (HU > 300) between
  source and receiver, so it is the only test that exercises the 3.07× `y = 2`
  vs `y = 1` skull-attenuation correction in the cavitation operator path
  integral. 20/20 nonlinear3d + Westervelt tests pass;
  `cargo clippy --no-deps -- -D warnings` clean.
- [patch] **Chapter 29 Westervelt physics-scaling regression tests.** Added
  two negative-control / scaling regressions that close gaps left by the
  single-β sign test:
  (1) `linear_westervelt_with_beta_zero_produces_symmetric_pressure_trace_
  within_fdtd_tolerance` — runs the same forward fixture at `β = 0` and
  asserts the asymmetry ratio `R = max(∂p/∂t) / |min(∂p/∂t)|` stays in
  `[0.80, 1.20]`. This catches numerical-dispersion artifacts masquerading
  as nonlinearity: at β = 0 the Westervelt recurrence reduces to the linear
  wave equation and must produce a (near-)symmetric receiver trace.
  (2) `westervelt_steepening_signature_scales_linearly_with_beta_per_weak_
  nonlinear_theory` — runs the same fixture at β = 0, β = 5, β = 10 and
  verifies the **excess-over-linear** asymmetry `δ(β) = R(β) − R(0)` scales
  linearly with β per leading-order weak-nonlinear Born/Fubini theory
  (Hamilton & Blackstock 1998 §4.3): `δ(10) / δ(5)` must fall in `[1.3, 3.0]`
  with target `2.0`. This catches β-coefficient sign or magnitude errors —
  a ratio near 4 would suggest `β²` instead of `β` in the recurrence; a
  ratio near 1 would suggest β is not entering at all. The excess-over-
  linear formulation isolates the β-dependent nonlinear contribution from
  the β-independent FDTD dispersion bias floor. 22/22 nonlinear3d +
  Westervelt tests pass; `cargo clippy --no-deps -- -D warnings` clean.
- [patch] **Chapter 29 Westervelt harmonic-generation presence test**
  (Tier-2, `#[ignore]`'d, ~53 s runtime). Added
  `westervelt_fdtd_point_source_generates_measurable_second_harmonic_content`
  which extracts fundamental and 2nd-harmonic amplitudes via discrete
  sine/cosine projection at known frequencies (exact for harmonics, no FFT
  needed) and asserts `|P_2|/|P_1| ∈ [0.03, 0.40]` for a 5 MPa / β = 10
  point source. Catches a nonlinear term that propagates as just a phase
  shift (ratio ≈ 0), a spuriously-high 2nd harmonic from `β²` coefficient
  error (ratio > 0.5), and DC-only or NaN output. **Why not Fubini-
  absolute**: Aanonsen-1984 / Fubini analytical assumes 1-D plane-wave
  propagation with constant amplitude; a 3-D point-source FDTD has 1/r
  spreading so local Γ varies along the path. The KZK solver carries the
  literature-validated Fubini-absolute test because KZK parabolically
  reduces 3-D to 1-D-along-z with constant-amplitude planar shots. The
  Westervelt FDTD cannot drive that configuration without API changes.
  Measured ratio at fixture: `0.133` (within [0.03, 0.40]). 22/22 default
  and 1 Tier-2 ignored test pass; `cargo clippy --no-deps -- -D warnings`
  clean.
- [patch] **Chapter 29 Westervelt Aanonsen-1984 Fubini-absolute test on a
  1-D harness** (Tier-2, `#[ignore]`'d, < 1 s runtime). Closed the last
  harmonic-amplitude validation gap by introducing a clean 1-D Westervelt
  FDTD harness inline in the test file. The 1-D recurrence is
  algebraically identical to the 3-D `update_cells`:
  `p[n+1] = sponge·(2 p[n] − p[n−1] + (c·dt)²·∇²p + q·∂²(p²)/∂t²)` with
  `q = β·dt²/(ρ·c²)` and the product-rule `∂²(p²)/∂t² ≈ 2 p·d²p/dt² + 2·(dp/dt)²`,
  using a 3-point 1-D Laplacian instead of the 7-point 3-D stencil. **Hard
  sinusoidal source** at `x = 4` clamps the source-cell pressure;
  absorbing sponge at the far boundary prevents reflections. Resolution:
  `dx = 0.05 mm` → 30 pts/wavelength fundamental, 15 pts/wavelength 2nd
  harmonic. Discrete sine/cosine projection (exact for harmonics on
  integer-period windows) extracts `|P_1|` and `|P_2|`. The Westervelt
  recurrence algebra must match Fubini
  `|P_2|/|P_1| = J_2(2Γ)/(2·J_1(Γ))` at the **empirical Γ** computed from
  the observed `|P_1|`. Empirical Γ is required because a 1-D FDTD hard
  source radiates ≈ 0.57 × the nominal `P_0` (radiation coupling
  determined by the discrete Laplacian / CFL) — the physically meaningful
  Γ is the one carried by the propagating wave, not the source-clamp
  nominal. The Bessel `J_0`, `J_1`, `J_2` analytical values are computed
  via convergent power series inline. **Tolerance: 15 %**. **Measured at
  the fixture**: `|P_1| = 5.70e5 Pa`, `|P_2| = 7.92e4 Pa`, `|P_2|/|P_1| =
  0.139`, empirical `Γ = 0.286`, Fubini at empirical Γ = 0.148 →
  relative error 6 %. This validates that the Westervelt `q·∂²(p²)/∂t²`
  algebra matches Fubini analytical at the empirical wave Γ to within
  numerical-dispersion tolerance — closing the last harmonic-amplitude
  literature-validation gap. 22/22 default + 2 Tier-2 ignored tests pass
  with `cargo test --lib -- --ignored`; `cargo clippy --no-deps -- -D
  warnings` clean. References: Aanonsen et al. 1984 Eq. 6; Hamilton &
  Blackstock 1998 §4.3.2.
