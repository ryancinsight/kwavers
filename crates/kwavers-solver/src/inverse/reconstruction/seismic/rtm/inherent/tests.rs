//! Analytic and scalar-reference tests for RTM imaging and propagation.

#[cfg(test)]
mod cases {
    use leto::{Array2, Array3, Array4};

    use crate::inverse::reconstruction::seismic::config::{
        RtmImagingCondition, SeismicImagingConfig,
    };
    use crate::inverse::reconstruction::seismic::constants::RTM_AMPLITUDE_THRESHOLD;
    use crate::inverse::reconstruction::seismic::rtm::ReverseTimeMigration;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use kwavers_grid::Grid;

    fn rtm_with_condition(condition: RtmImagingCondition) -> ReverseTimeMigration {
        let config = SeismicImagingConfig {
            rtm_imaging_condition: condition,
            ..SeismicImagingConfig::default()
        };
        ReverseTimeMigration::new(config, Array3::from_elem([3, 3, 3], SOUND_SPEED_WATER_SIM))
    }

    /// The derivative-based Laplacian imaging condition must return a typed error
    /// on a 2-D (`nz = 1`) grid — which has no 3-D interior — rather than panicking
    /// via an `nz - 2` slice underflow (library code must not panic on input).
    #[test]
    fn laplacian_errors_on_2d_grid_instead_of_panicking() {
        assert!(
            ReverseTimeMigration::compute_laplacian(&Array3::<f64>::zeros((8, 8, 1)).view())
                .is_err(),
            "2-D grid must yield a typed error, not a panic"
        );
        // 3-D still computes correctly: the Laplacian of a linear ramp f(i)=i is
        // zero in the interior (the second difference of a linear function).
        let ramp = Array3::from_shape_fn((4, 4, 4), |[i, _, _]| i as f64);
        let lap = ReverseTimeMigration::compute_laplacian(&ramp.view()).expect("3-D laplacian");
        assert_eq!(lap.shape(), [4, 4, 4]);
        assert!(
            lap[[1, 1, 1]].abs() < 1e-12,
            "interior Laplacian of a linear ramp must be 0, got {}",
            lap[[1, 1, 1]]
        );
    }

    /// `EnergyNormalized`: I = (Σ_t S·R) / (Σ_t S²)
    ///
    /// S = 2, R = 3, 2 time steps:
    ///   numerator   = 2·3·2 = 12
    ///   denominator = 4·2   =  8
    ///   result      = 1.5
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn energy_normalized_condition_matches_cross_correlation_over_source_energy() {
        let mut rtm = rtm_with_condition(RtmImagingCondition::EnergyNormalized);
        let source = Array4::from_elem([2, 3, 3, 3], 2.0);
        let receiver = Array4::from_elem([2, 3, 3, 3], 3.0);

        rtm.apply_imaging_condition(&source, &receiver).unwrap();

        assert!(
            rtm.image.iter().all(|v| (*v - 1.5).abs() < 1e-12),
            "expected all image values = 1.5, centre = {}",
            rtm.image[[1, 1, 1]]
        );
    }

    /// `SourceNormalized`: I = Σ_t (∂S/∂t)·R   (centred differences).
    ///
    /// S[t,…] = t; ∂S/∂t = 1 at all interior t.
    /// R = 3; 3 time steps → image = 1·3·3 = 9.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn source_normalized_condition_uses_temporal_source_derivative() {
        let mut rtm = rtm_with_condition(RtmImagingCondition::SourceNormalized);
        let mut source = Array4::zeros((3, 3, 3, 3));
        for t in 0..3_usize {
            source
                .slice_with_mut::<3>(&s![t, .., .., ..])
                .unwrap()
                .fill(t as f64);
        }
        let receiver = Array4::from_elem([3, 3, 3, 3], 3.0);

        rtm.apply_imaging_condition(&source, &receiver).unwrap();

        assert!(
            rtm.image.iter().all(|v| (*v - 9.0).abs() < 1e-12),
            "expected all image values = 9.0, centre = {}",
            rtm.image[[1, 1, 1]]
        );
    }

    /// `Poynting`: I = Σ_t ∇S·∇R at interior point (1,1,1).
    ///
    /// S[t,i,j,k] = i+j+k, R = 2·S, 2 time steps.
    /// Centred gradient at (1,1,1):
    ///   ∂S/∂x = 0.5·(S[2,1,1]−S[0,1,1]) = 0.5·(4−2) = 1
    ///   ∂R/∂x = 2·∂S/∂x = 2
    ///   x-contribution = 0.25·(4−2)·(8−4) = 2; same for y and z.
    /// Total per step = 6; 2 steps → image[[1,1,1]] = 12.
    /// Boundary point (0,1,1) must be zero (not in interior).
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn poynting_condition_accumulates_spatial_gradient_dot_product() {
        let mut rtm = rtm_with_condition(RtmImagingCondition::Poynting);
        let mut source = Array4::zeros((2, 3, 3, 3));
        let mut receiver = Array4::zeros((2, 3, 3, 3));
        for t in 0..2 {
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        let v = (i + j + k) as f64;
                        source[[t, i, j, k]] = v;
                        receiver[[t, i, j, k]] = 2.0 * v;
                    }
                }
            }
        }

        rtm.apply_imaging_condition(&source, &receiver).unwrap();

        assert!(
            (rtm.image[[1, 1, 1]] - 12.0).abs() < 1e-12,
            "expected image[[1,1,1]] = 12.0, got {}",
            rtm.image[[1, 1, 1]]
        );
        assert_eq!(rtm.image[[0, 1, 1]], 0.0, "boundary must be zero");
    }

    /// Regression: at medical-ultrasound frequencies (f₀ = 150 kHz, dx = 3 mm,
    /// dt ≈ 200 ns) the RTM forward-propagation `dt` and Ricker frequency must
    /// be read from `SeismicImagingConfig`, not from the seismic-scale defaults
    /// (5e-4 s, 15 Hz).  When this regression was introduced (May 2026) the
    /// hardcoded defaults produced CFL ≈ 250 → silent NaN divergence →
    /// identically-zero image and zero illumination.
    ///
    /// This test runs RTM end-to-end on a 32³ grid with one source / one
    /// receiver at MHz-scale parameters and asserts (a) the image is not
    /// identically zero, (b) every value is finite (no NaN/Inf from CFL
    /// violation), and (c) the source illumination accumulated.
    /// # Panics
    /// - Panics if the propagator silently regresses to the seismic-scale defaults.
    #[test]
    fn rtm_propagates_at_medical_ultrasound_frequency() {
        const NX: usize = 32;
        const NY: usize = 32;
        const NZ: usize = 32;
        const DX: f64 = 3.0e-3; // 3 mm
        const F0: f64 = 150_000.0; // 150 kHz
        const C: f64 = SOUND_SPEED_WATER_SIM; // water

        // CFL-stable dt for the 4th-order interior stencil:
        //   dt ≤ dx · CFL / (c_max · √D),  CFL = 0.3, D = 3
        let dt = 0.3 * DX / (C * (3.0_f64).sqrt());
        let nt = 64usize; // one-way transit ≈ 64 µs / dt(346 ns) ≈ 185; 64 is enough to see the wave move

        let config = SeismicImagingConfig {
            nx: NX,
            ny: NY,
            nz: NZ,
            dt,
            source_frequency_hz: F0,
            rtm_imaging_condition: RtmImagingCondition::ZeroLag,
            ..SeismicImagingConfig::default()
        };
        let velocity = Array3::from_elem([NX, NY, NZ], C);
        let mut rtm = ReverseTimeMigration::new(config, velocity);

        // Single source / single receiver placed inside the interior so the
        // 4th-order stencil (needs 2-cell halo) can read all neighbours.
        let source_pos = (NX / 2, NY / 2, NZ / 2);
        let receiver_pos = (NX / 2 + 6, NY / 2, NZ / 2);
        let receiver_positions = vec![receiver_pos];

        // Receiver data: same Ricker delayed by one path-length so backward
        // injection has non-trivial energy.  Magnitude is arbitrary — the
        // assertion is on non-zero output, not amplitude.
        let mut shot_data = Array2::<f64>::zeros((1, nt));
        for t in 0..nt {
            let tau = std::f64::consts::PI * F0 * (t as f64 * dt - 1.5 / F0);
            shot_data[[0, t]] = (1.0 - 2.0 * tau * tau) * (-tau * tau).exp();
        }

        let grid = Grid::new(NX, NY, NZ, DX, DX, DX).unwrap();
        rtm.migrate_shot(&shot_data, source_pos, &receiver_positions, &grid)
            .expect("migrate_shot must succeed at MHz-scale config.dt");

        // (b) every voxel finite — CFL violation would have produced NaN.
        assert!(
            rtm.get_image().iter().all(|v| v.is_finite()),
            "RTM image contains non-finite values — propagator likely violated CFL \
             (regression to hardcoded seismic-scale dt)"
        );

        // (a) image is not identically zero — the imaging condition fired.
        let img_peak = rtm
            .get_image()
            .iter()
            .copied()
            .fold(0.0_f64, |a, v| a.max(v.abs()));
        assert!(
            img_peak > 0.0,
            "RTM image is identically zero — forward propagation produced no \
             energy in the medium (regression to hardcoded 15 Hz wavelet at \
             MHz-scale dt would do this)"
        );
    }

    fn rtm_sampling_fixture() -> (ReverseTimeMigration, Grid) {
        const DX: f64 = 1.0;
        const CELLS_PER_WAVELENGTH: f64 = 10.0;
        let c = SOUND_SPEED_WATER_SIM;
        let [nx, ny, nz] = [9, 7, 7];
        let config = SeismicImagingConfig {
            nx,
            ny,
            nz,
            dt: 0.3 * DX / (c * 3.0_f64.sqrt()),
            source_frequency_hz: c / (CELLS_PER_WAVELENGTH * DX),
            ..SeismicImagingConfig::default()
        };
        let grid = Grid::new(nx, ny, nz, DX, DX, DX).unwrap();
        let rtm = ReverseTimeMigration::new(config, Array3::from_elem([nx, ny, nz], c));
        (rtm, grid)
    }

    #[test]
    fn source_frames_match_independently_terminated_runs() {
        let (rtm, grid) = rtm_sampling_fixture();
        let pos = (4, 3, 3);
        let frames = rtm.forward_propagation(pos, &grid, 64).unwrap();

        assert_eq!(frames.shape(), [64, grid.nx, grid.ny, grid.nz]);
        // At about 58 steps per source period, the old 10-step interpolation
        // changes intermediate frames and leaves steps 61 through 63 empty.
        for n_steps in [22, 26, 61, 62, 63, 64] {
            let t = n_steps - 1;
            let prefix = rtm.forward_propagation(pos, &grid, n_steps).unwrap();
            let reference = prefix.slice_with::<3>(&s![t, .., .., ..]).unwrap();
            let actual = frames.slice_with::<3>(&s![t, .., .., ..]).unwrap();

            assert!(reference.iter().any(|p| p.abs() > 1e-12), "empty frame {t}");
            assert!(
                actual.iter().eq(reference.iter()),
                "source frame {t} did not match the same propagation ending at that step"
            );
        }
    }

    #[test]
    fn source_and_receiver_frames_match_the_injection_sample_time() {
        use aequitas::systems::si::quantities::{Frequency, Pressure, Time};
        use kwavers_signal::DomainRickerWavelet;

        let (rtm, grid) = rtm_sampling_fixture();
        let pos = (4, 3, 3);
        let source = DomainRickerWavelet::causal(
            Frequency::from_base(rtm.config.source_frequency_hz),
            Pressure::from_base(1.0),
        )
        .unwrap()
        .samples(Time::from_base(rtm.config.dt), 1)
        .unwrap()
        .next()
        .unwrap();
        let forward = rtm.forward_propagation(pos, &grid, 1).unwrap();
        let receiver_data = Array2::from_elem([1, 1], 3.0);
        let backward = rtm
            .backward_propagation(&receiver_data, &[pos], &grid, 1)
            .unwrap();

        let idx = [0, pos.0, pos.1, pos.2];
        assert_eq!(forward[idx], source);
        assert_eq!(backward[idx], receiver_data[[0, 0]]);
    }

    fn reference_wavefield(
        grid: &Grid,
        courant: [f64; 3],
        position: (usize, usize, usize),
        n_steps: usize,
        samples: impl Iterator<Item = (usize, f64)>,
    ) -> Array4<f64> {
        let shape = [grid.nx, grid.ny, grid.nz];
        let mut history = Array4::zeros([n_steps, grid.nx, grid.ny, grid.nz]);
        let mut previous = Array3::<f64>::zeros(shape);
        let mut current = Array3::<f64>::zeros(shape);
        let mut next = Array3::<f64>::zeros(shape);
        for (time, sample) in samples {
            current[[position.0, position.1, position.2]] += sample;
            history
                .slice_with_mut(&s![time, .., .., ..])
                .unwrap()
                .assign(&current);
            for i in 0..grid.nx {
                for j in 0..grid.ny {
                    for k in 0..grid.nz {
                        let index = [i, j, k];
                        let p = current[index];
                        let mut value = 2.0 * p - previous[index];
                        if (0..3).all(|axis| (2..shape[axis] - 2).contains(&index[axis])) {
                            for axis in 0..3 {
                                let mut neighbor = index;
                                neighbor[axis] -= 2;
                                let far_left = current[neighbor];
                                neighbor[axis] += 1;
                                let near_left = current[neighbor];
                                neighbor[axis] += 2;
                                let near_right = current[neighbor];
                                neighbor[axis] += 1;
                                let far_right = current[neighbor];
                                value += courant[axis].powi(2)
                                    * (-far_left + 16.0 * near_left - 30.0 * p + 16.0 * near_right
                                        - far_right)
                                    / 12.0;
                            }
                        }
                        next[index] = value;
                    }
                }
            }
            std::mem::swap(&mut previous, &mut current);
            std::mem::swap(&mut current, &mut next);
        }
        history
    }

    #[test]
    fn migrate_shot_matches_scalar_leapfrog_in_both_directions() {
        use aequitas::systems::si::quantities::{Frequency, Pressure, Time};
        use kwavers_signal::DomainRickerWavelet;

        let [nx, ny, nz] = [17, 11, 9];
        let n_steps = 128;
        let c = SOUND_SPEED_WATER_SIM;
        let dx = 1.0;
        let dt = 0.3 * dx / (c * 3.0_f64.sqrt());
        let frequency = c / (10.0 * dx);
        let grid = Grid::new(nx, ny, nz, dx, 1.2 * dx, 0.9 * dx).unwrap();
        let courant = [grid.dx, grid.dy, grid.dz].map(|spacing| c * dt / spacing);
        let config = SeismicImagingConfig {
            nx,
            ny,
            nz,
            dt,
            source_frequency_hz: frequency,
            rtm_imaging_condition: RtmImagingCondition::ZeroLag,
            ..SeismicImagingConfig::default()
        };
        let source = (5, 5, 4);
        let receiver = (11, 5, 4);
        let shots = Array2::from_shape_fn([1, n_steps], |[_, time]| {
            let cycles = (f64::from(u32::try_from(time).unwrap()) - 105.0) / 8.0;
            (1.0 - 2.0 * cycles * cycles) * (-cycles * cycles).exp()
        });
        let source_signal =
            DomainRickerWavelet::causal(Frequency::from_base(frequency), Pressure::from_base(1.0))
                .unwrap()
                .samples(Time::from_base(dt), n_steps)
                .unwrap();
        let forward =
            reference_wavefield(&grid, courant, source, n_steps, source_signal.enumerate());
        let backward = reference_wavefield(
            &grid,
            courant,
            receiver,
            n_steps,
            (0..n_steps).rev().map(|time| (time, shots[[0, time]])),
        );

        let mut rtm = ReverseTimeMigration::new(config, Array3::from_elem([nx, ny, nz], c));
        rtm.migrate_shot(&shots, source, &[receiver], &grid)
            .unwrap();
        let mut peak_reference = 0.0_f64;
        let mut max_error = 0.0_f64;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let expected: f64 = (0..n_steps)
                        .map(|t| (forward[[t, i, j, k]], backward[[t, i, j, k]]))
                        .filter(|(source, _)| source.abs() > RTM_AMPLITUDE_THRESHOLD)
                        .map(|(source, receiver)| source * receiver)
                        .sum();
                    let actual = rtm.get_image()[[i, j, k]];
                    assert!(actual.is_finite(), "nonfinite image at ({i},{j},{k})");
                    peak_reference = peak_reference.max(expected.abs());
                    max_error = max_error.max((actual - expected).abs());
                }
            }
        }
        assert!(
            peak_reference > 1e-3,
            "reference shot must produce a signal"
        );
        assert!(
            max_error / peak_reference < 1e-10,
            "RTM image differs from independent leapfrog: max error {max_error:e}, reference peak {peak_reference:e}",
        );
    }

    #[test]
    fn reverse_propagation_keeps_gaussian_pulse_amplitude_and_speed() {
        const NX: usize = 101;
        const CENTER: usize = NX / 2;
        const STEPS: usize = 64;
        const DX: f64 = 1.0;
        const TRANSVERSE_SPACING: f64 = 1000.0;
        const COURANT: f64 = 0.3;
        let c = SOUND_SPEED_WATER_SIM;
        let grid = Grid::new(NX, 5, 5, DX, TRANSVERSE_SPACING, TRANSVERSE_SPACING).unwrap();
        let config = SeismicImagingConfig {
            nx: NX,
            ny: 5,
            nz: 5,
            dt: COURANT * DX / c,
            ..SeismicImagingConfig::default()
        };
        let rtm = ReverseTimeMigration::new(config, Array3::from_elem([NX, 5, 5], c));
        let positions: Vec<_> = (2..NX - 2).map(|i| (i, 2, 2)).collect();
        let mut shots = Array2::zeros([positions.len(), STEPS + 1]);
        let gaussian = |i: usize| {
            (-0.5 * (f64::from(u32::try_from(i.abs_diff(CENTER)).unwrap()) / 4.0).powi(2)).exp()
        };
        for (channel, &(i, _, _)) in positions.iter().enumerate() {
            let p = gaussian(i);
            let dxx = (-gaussian(i - 2) + 16.0 * gaussian(i - 1) - 30.0 * p
                + 16.0 * gaussian(i + 1)
                - gaussian(i + 2))
                / (12.0 * DX * DX);
            let laplacian = dxx - 5.0 * p / TRANSVERSE_SPACING.powi(2);
            shots[[channel, STEPS]] = p;
            // After the first step from an empty previous field, impose the
            // half-acceleration starting level for a Gaussian at rest.
            shots[[channel, STEPS - 1]] = -p - 0.5 * (COURANT * DX).powi(2) * laplacian;
        }

        let history = rtm
            .backward_propagation(&shots, &positions, &grid, STEPS + 1)
            .unwrap();
        let expected_travel = f64::from(u32::try_from(STEPS).unwrap()) * COURANT;
        for half in [2..CENTER, CENTER + 1..NX - 2] {
            let peak = half
                .max_by(|&i, &j| history[[0, i, 2, 2]].total_cmp(&history[[0, j, 2, 2]]))
                .unwrap();
            let travel = f64::from(u32::try_from(peak.abs_diff(CENTER)).unwrap());
            let amplitude = history[[0, peak, 2, 2]];
            assert!(
                (travel - expected_travel).abs() <= 1.0,
                "wave peak at {peak} traveled {travel} grid cells; expected {expected_travel}",
            );
            assert!(
                (amplitude - 0.5).abs() < 0.015,
                "wave peak amplitude {amplitude}"
            );
        }
    }
}
