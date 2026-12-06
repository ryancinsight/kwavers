use super::*;
use kwavers_medium::HomogeneousMedium;

#[test]
fn heat_source_matches_absorbed_intensity_formula() {
    let grid = Grid::new(3, 3, 3, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
    let density = 1_000.0;
    let sound_speed = 1_500.0;
    let absorption = 3.0;
    let mut medium = HomogeneousMedium::new(density, sound_speed, 0.0, 0.0, &grid);
    medium
        .set_acoustic_properties(absorption, 0.0, 5.0)
        .unwrap();
    let medium: Arc<dyn Medium> = Arc::new(medium);
    let parameters = DomainTherapyParameters::new(1.0e6, 1.0e6, 1.0);
    let calculator =
        TherapyCalculator::new(DomainTherapyModality::HIFU, parameters, &grid).unwrap();
    let pressure = Array3::from_shape_vec(
        [3, 3, 3],
        (0..27).map(|i| f64::from(i) * 10.0).collect(),
    )
    .unwrap();

    let heat_source = calculator
        .calculate_heat_source(&pressure, &medium, &grid)
        .unwrap();
    // Q = 2αI with I = p²/(2ρc), i.e. Q = α·p²/(ρc), where α is the
    // typed Np/m value: the stored 3.0 dB/(cm·MHz^y) prefactor converted
    // × DB_TO_NP [Np/dB] × 100 [cm/m] (Szabo 1994; y = 0 here).
    use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
    let alpha_np_m = absorption * DB_TO_NP * 100.0;
    let expected = pressure.mapv(|p| alpha_np_m * p * p / (density * sound_speed));

    // Exact equality is not expected: the calculator forms Q = 2αI with
    // I = p²/(2ρc), a different operation order from the α·p²/(ρc) closed
    // form below. Agreement must hold to 1e-12 relative.
    for (got, want) in heat_source.iter().zip(expected.iter()) {
        assert!(
            (got / want - 1.0).abs() <= 1e-12 || (got == want),
            "Q mismatch: got {got}, want {want}"
        );
    }
}

#[test]
fn calculate_writes_back_solved_temperature_and_advances_full_dt() {
    let grid = Grid::new(4, 4, 4, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
    let density = 1_000.0;
    let sound_speed = 1_500.0;
    let absorption = 3.0;
    let mut medium = HomogeneousMedium::new(density, sound_speed, 0.0, 0.0, &grid);
    medium
        .set_acoustic_properties(absorption, 0.0, 5.0)
        .unwrap();
    let medium: Arc<dyn Medium> = Arc::new(medium);
    let parameters = DomainTherapyParameters::new(1.0e6, 1.0e6, 1.0);
    let mut calculator =
        TherapyCalculator::new(DomainTherapyModality::HIFU, parameters, &grid).unwrap();

    // Uniform peak-amplitude pressure → uniform heat source
    // Q = α·p²/(ρc), α the typed Np/m value (see the heat-source test).
    use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
    let alpha_np_m = absorption * DB_TO_NP * 100.0;
    // Peak pressure chosen so Q = α·p²/(ρc) ≈ 1e8 W/m³.
    let peak_pressure = 2_084_000.0;
    let pressure = Array3::from_elem((4, 4, 4), peak_pressure);
    let heat_source_q = alpha_np_m * peak_pressure * peak_pressure / (density * sound_speed);

    let mut temperature = Array3::from_elem((4, 4, 4), BODY_TEMPERATURE_C);
    let dt = 0.1;
    for _ in 0..10 {
        calculator
            .calculate(&pressure, &mut temperature, dt, &medium, &grid)
            .unwrap();
    }

    // Over the full 10 × 0.1 s the caller-visible field must rise by
    // ≈ Q/(ρ·c_p) × 1 s (≈ 26.5 K for Q ≈ 1e8 W/m³). Perfusion,
    // metabolic heat, and diffusion of a uniform field perturb this by
    // < 0.1%. Before the fix the field never changed (the solved
    // temperature was never written back) and each call advanced the
    // solver by only its 1 ms internal step.
    let expected_rise = heat_source_q / (DENSITY_TISSUE * SPECIFIC_HEAT_TISSUE) * (10.0 * dt);
    let centre_rise = temperature[[2, 2, 2]] - BODY_TEMPERATURE_C;
    assert!(
        centre_rise > 0.9 * expected_rise && centre_rise < 1.1 * expected_rise,
        "caller field rise {centre_rise} K, expected ≈ {expected_rise} K"
    );
    assert!(
        calculator.metrics.peak_temperature > BODY_TEMPERATURE_C + 0.9 * expected_rise,
        "peak temperature {} °C does not reflect the solved field",
        calculator.metrics.peak_temperature
    );
    assert!(
        calculator.metrics.thermal_dose > 100.0,
        "thermal dose {} CEM43 does not reflect the solved field",
        calculator.metrics.thermal_dose
    );
}

fn heating_medium(grid: &Grid) -> Arc<dyn Medium> {
    let mut medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, grid);
    medium.set_acoustic_properties(3.0, 0.0, 5.0).unwrap();
    Arc::new(medium)
}

fn calculator(grid: &Grid) -> TherapyCalculator {
    TherapyCalculator::new(
        DomainTherapyModality::HIFU,
        DomainTherapyParameters::new(1e6, 1e6, 1.0),
        grid,
    )
    .unwrap()
}

#[test]
fn dose_is_independent_of_grouping_the_same_accepted_time_grid() {
    let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = heating_medium(&grid);
    let pressure = Array3::from_elem([4, 4, 4], 2_084_000.0);
    let run = |durations: &[f64]| {
        let mut calc = calculator(&grid);
        let mut temperature = Array3::from_elem([4, 4, 4], BODY_TEMPERATURE_C);
        for &dt in durations {
            calc.calculate(&pressure, &mut temperature, dt, &medium, &grid)
                .unwrap();
        }
        (temperature, calc.metrics.thermal_dose)
    };
    let reference = run(&[1.0]);
    for durations in [vec![0.1; 10], vec![0.001; 1000]] {
        let actual = run(&durations);
        assert_eq!(actual.0, reference.0);
        assert_eq!(actual.1, reference.1);
    }
    use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
    let heat = 3.0 * DB_TO_NP * 100.0 * 2_084_000.0_f64.powi(2) / (1000.0 * 1500.0);
    let capacity = DENSITY_TISSUE * SPECIFIC_HEAT_TISSUE;
    let perfusion = TISSUE_PERFUSION_RATE * BLOOD_SPECIFIC_HEAT / capacity;
    let mut t = BODY_TEMPERATURE_C;
    let mut dose = 0.0;
    for _ in 0..1000 {
        t += 0.001 * ((heat + 420.0) / capacity - perfusion * (t - BODY_TEMPERATURE_C));
        if t > BODY_TEMPERATURE_C {
            let r: f64 = if t < 43.0 { 0.25 } else { 0.5 };
            dose += (0.001 / 60.0) * r.powf(43.0 - t);
        }
    }
    assert!((reference.0[[2, 2, 2]] - t).abs() < 1e-10);
    assert!((reference.1 / dose - 1.0).abs() < 1e-10);
    let tail = run(&[0.0035]);
    let separated = run(&[0.001, 0.001, 0.001, 0.0005]);
    assert!((tail.1 / separated.1 - 1.0).abs() < 1e-12);
    assert!((tail.0[[2, 2, 2]] - separated.0[[2, 2, 2]]).abs() < 1e-12);
}

#[test]
fn fine_grid_heats_and_invalid_durations_do_not_mutate_state() {
    let grid = Grid::new(4, 4, 4, 1e-5, 1e-5, 1e-5).unwrap();
    let mut calc = calculator(&grid);
    assert!(calc.thermal.as_ref().unwrap().dt() < 0.001);
    let medium = heating_medium(&grid);
    let pressure = Array3::from_elem([4, 4, 4], 2_084_000.0);
    let mut temperature = Array3::from_elem([4, 4, 4], BODY_TEMPERATURE_C);
    calc.calculate(&pressure, &mut temperature, 0.0001, &medium, &grid)
        .unwrap();
    assert!(temperature[[2, 2, 2]] > BODY_TEMPERATURE_C);
    assert!(calc.metrics.thermal_dose > 0.0);
    let before = temperature.clone();
    let dose = calc.metrics.thermal_dose;
    for dt in [-1.0, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(matches!(
            calc.calculate(&pressure, &mut temperature, dt, &medium, &grid),
            Err(KwaversError::InvalidInput(message)) if message.contains("Therapy duration")
        ));
        assert_eq!(temperature, before);
        assert_eq!(calc.thermal.as_ref().unwrap().get_temperature(), &before);
        assert_eq!(calc.metrics.thermal_dose, dose);
    }
    calc.calculate(&pressure, &mut temperature, 0.0, &medium, &grid)
        .unwrap();
    assert_eq!(temperature, before);
    assert_eq!(calc.metrics.thermal_dose, dose);
    let invalid = Grid::new(2, 2, 1, 1e-3, 1e-3, 1e-3).unwrap();
    assert!(matches!(
        TherapyCalculator::new(
            DomainTherapyModality::HIFU,
            DomainTherapyParameters::new(1e6, 1e6, 1.0),
            &invalid,
        ),
        Err(KwaversError::InvalidInput(message)) if message.contains("at least three points")
    ));
}
