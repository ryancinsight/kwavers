use super::config::GpuThermalAcousticConfig;
use super::{
    GpuThermalAcousticBuffers, GpuThermalAcousticSolver, ThermalAcousticBufferProvider,
    ThermalAcousticSolverProvider, WgpuThermalAcousticBuffers, WgpuThermalAcousticSolverProvider,
};

#[test]
fn thermal_acoustic_buffers_are_generic_over_provider_trait() {
    fn assert_provider<P>()
    where
        P: ThermalAcousticBufferProvider,
    {
        let _ = core::mem::size_of::<GpuThermalAcousticBuffers<P>>();
    }

    assert_provider::<WgpuThermalAcousticBuffers>();
}

#[test]
fn wgpu_thermal_acoustic_buffers_declare_native_scalar() {
    fn assert_scalar<P>()
    where
        P: ThermalAcousticBufferProvider<Scalar = f32>,
    {
        let _ = core::mem::size_of::<GpuThermalAcousticBuffers<P>>();
    }

    assert_scalar::<WgpuThermalAcousticBuffers>();
}

#[test]
fn thermal_acoustic_solver_is_generic_over_provider_trait() {
    fn assert_provider<P>()
    where
        P: ThermalAcousticSolverProvider,
    {
        let _ = core::mem::size_of::<GpuThermalAcousticSolver<P>>();
        let _ = core::mem::size_of::<<P as crate::backend::provider::GpuProviderBackend>::Device>();
    }

    assert_provider::<WgpuThermalAcousticSolverProvider>();
}

#[test]
fn test_config_validation() {
    let config = GpuThermalAcousticConfig::default();
    config.validate().unwrap();
}

#[test]
fn test_config_cfl_acoustic_violation() {
    let config = GpuThermalAcousticConfig {
        dt: 1.0,
        ..Default::default()
    };
    let err = config.validate().unwrap_err();
    assert!(format!("{err:?}").contains("acoustic"));
}

#[test]
fn test_config_cfl_thermal_violation() {
    let config = GpuThermalAcousticConfig {
        alpha_thermal: 30.0,
        ..Default::default()
    };
    let err = config.validate().unwrap_err();
    assert!(format!("{err:?}").contains("thermal"));
}

#[test]
fn test_config_invalid_grid() {
    let config = GpuThermalAcousticConfig {
        nx: 0,
        ..Default::default()
    };
    assert!(config.validate().is_err());
}

#[test]
fn test_default_config_valid() {
    let config = GpuThermalAcousticConfig::default();
    config.validate().unwrap();

    let max_c = config.c_ref + config.dc_dT * 10.0;
    let cfl_ac = max_c * config.dt / config.dx.min(config.dy).min(config.dz);
    assert!(cfl_ac < 0.3);

    let cfl_th = config.alpha_thermal * config.dt / (config.dx * config.dx);
    assert!(cfl_th < 0.25);
}

/// The config is uploaded raw into the WGSL `Config` uniform; pin the
/// total size so a field added on only one side of the Rust/WGSL mirror
/// is caught. 17 original fields (68 B) + c_p + c_b appended (8 B) = 76 B.
#[test]
fn test_config_layout_size_includes_specific_heats() {
    assert_eq!(core::mem::size_of::<GpuThermalAcousticConfig>(), 76);
}

#[test]
fn test_config_rejects_nonpositive_c_p() {
    let config = GpuThermalAcousticConfig {
        c_p: 0.0,
        ..Default::default()
    };
    assert!(config.validate().is_err());
}

/// Shader-source regression (issue #1261): the thermal pass must convert
/// volumetric heating (W/m³) into a temperature rate through ρ·c_p, double
/// the α-weighted acoustic term (intensity decays as exp(−2αx)), and run
/// the Pennes perfusion sink through c_b/(ρ·c_p) — not add Q_ac to dT/dt
/// raw and not use w_b as a bare 1/s rate. This VM has no GPU, so the
/// WGSL is asserted at source level; the numeric content of the same
/// formula is asserted against the host reference below.
#[test]
fn thermal_shader_uses_pennes_rate_form() {
    let wgsl = super::shader::thermal_acoustic_wgsl();
    assert!(
        wgsl.contains("c_p: f32") && wgsl.contains("c_b: f32"),
        "WGSL Config must carry c_p and c_b, mirroring the Rust struct"
    );
    assert!(
        wgsl.contains("(cfg.Q_met + 2.0 * Q_ac[idx]) / rho_cp"),
        "heating must enter as (Q_met + 2·Q_ac)/(ρ·c_p)"
    );
    assert!(
        wgsl.contains("(cfg.w_b * cfg.c_b / rho_cp) * (cfg.T_arterial - T)"),
        "perfusion must enter as (w_b·c_b/(ρ·c_p))·(T_arterial − T)"
    );
    assert!(
        !wgsl.contains("+ cfg.Q_met + Q_ac[idx]"),
        "raw Q addition to dT/dt must be gone"
    );
}

/// Numeric regression (issue #1261): uniform 1 MPa peak CW field at the
/// default config, zero perfusion, no metabolic heat, uniform temperature
/// (∇²T = 0, T = T_ref so ρ = ρ_ref, c = c_ref).
///
/// ⟨p²⟩ = P²/2 = 5·10¹¹ Pa²; Q_ac = α·⟨p²⟩/(ρ·c) ≈ 1.546·10⁵ W/m³ (the
/// quantity the pre-fix shader added directly to dT/dt, in K/s);
/// the correct rate is (2·Q_ac)/(ρ·c_p) ≈ 0.0818 K/s.
#[test]
fn thermal_rate_cw_heating_matches_pennes_value() {
    let config = GpuThermalAcousticConfig {
        w_b: 0.0, // zero perfusion
        ..Default::default()
    };
    let rho = config.rho_ref;
    let c = config.c_ref;
    let p_peak = 1.0e6_f32;
    let mean_square_p = p_peak * p_peak / 2.0;
    let q_ac = config.alpha_ac * mean_square_p / (rho * c);
    assert!(
        (q_ac - 154_607.3).abs() < 1.0,
        "Q_ac sanity: expected ≈154607 W/m³, got {q_ac}"
    );

    let rate = config.thermal_rate_k_per_s(0.0, config.T_ref, rho, q_ac);
    assert!(
        (rate - 0.0818).abs() < 5.0e-4,
        "CW heating rate: expected ≈0.0818 K/s, got {rate}"
    );

    // The dedicated heating helper must agree with the thermal-rate path.
    let q = config.acoustic_heating_w_per_m3(mean_square_p, rho, c);
    let rate_via_q = q / (rho * config.c_p);
    assert!(
        (rate_via_q - rate).abs() < 1.0e-6,
        "heating helper {rate_via_q} disagrees with thermal rate {rate}"
    );
}

/// Numeric regression (issue #1261): the Pennes perfusion coefficient at
/// the defaults is w_b·c_b/(ρ·c_p) ≈ 0.00478 s⁻¹, not w_b = 5 s⁻¹.
#[test]
fn perfusion_rate_matches_pennes_coefficient() {
    let config = GpuThermalAcousticConfig::default();
    let rate = config.perfusion_rate_per_s(config.rho_ref);
    assert!(
        (rate - 0.004_784_4).abs() < 2.0e-5,
        "perfusion coefficient: expected ≈0.004784 s⁻¹, got {rate}"
    );

    // A 1 K arterial–tissue difference drives exactly that rate when all
    // other terms are zero.
    let d_t = config.thermal_rate_k_per_s(0.0, config.T_arterial - 1.0, config.rho_ref, 0.0);
    assert!(
        (d_t - rate).abs() < 1.0e-6,
        "1 K perfusion drive: expected {rate} K/s, got {d_t}"
    );
}

#[test]
fn thermal_uniform_field_order_matches_host_offsets() {
    let shader = super::shader::thermal_acoustic_wgsl();
    let config = shader.split("struct Config {").nth(1).unwrap();
    let fields: Vec<_> = config
        .split('}')
        .next()
        .unwrap()
        .lines()
        .filter_map(|line| line.trim().split_once(':').map(|(name, _)| name))
        .collect();
    let host = [
        ("nx", core::mem::offset_of!(GpuThermalAcousticConfig, nx)),
        ("ny", core::mem::offset_of!(GpuThermalAcousticConfig, ny)),
        ("nz", core::mem::offset_of!(GpuThermalAcousticConfig, nz)),
        ("dx", core::mem::offset_of!(GpuThermalAcousticConfig, dx)),
        ("dy", core::mem::offset_of!(GpuThermalAcousticConfig, dy)),
        ("dz", core::mem::offset_of!(GpuThermalAcousticConfig, dz)),
        ("dt", core::mem::offset_of!(GpuThermalAcousticConfig, dt)),
        (
            "c_ref",
            core::mem::offset_of!(GpuThermalAcousticConfig, c_ref),
        ),
        (
            "dc_dT",
            core::mem::offset_of!(GpuThermalAcousticConfig, dc_dT),
        ),
        (
            "rho_ref",
            core::mem::offset_of!(GpuThermalAcousticConfig, rho_ref),
        ),
        (
            "drho_dT",
            core::mem::offset_of!(GpuThermalAcousticConfig, drho_dT),
        ),
        (
            "T_ref",
            core::mem::offset_of!(GpuThermalAcousticConfig, T_ref),
        ),
        (
            "alpha_thermal",
            core::mem::offset_of!(GpuThermalAcousticConfig, alpha_thermal),
        ),
        (
            "alpha_ac",
            core::mem::offset_of!(GpuThermalAcousticConfig, alpha_ac),
        ),
        (
            "T_arterial",
            core::mem::offset_of!(GpuThermalAcousticConfig, T_arterial),
        ),
        ("w_b", core::mem::offset_of!(GpuThermalAcousticConfig, w_b)),
        (
            "Q_met",
            core::mem::offset_of!(GpuThermalAcousticConfig, Q_met),
        ),
        ("c_p", core::mem::offset_of!(GpuThermalAcousticConfig, c_p)),
        ("c_b", core::mem::offset_of!(GpuThermalAcousticConfig, c_b)),
    ];
    assert_eq!(fields.len(), host.len());
    for (index, (name, offset)) in host.into_iter().enumerate() {
        assert_eq!(fields[index], name);
        assert_eq!(offset, index * 4);
    }
}

#[test]
fn rejects_nonfinite_specific_heats() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(GpuThermalAcousticConfig {
            c_p: invalid,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(GpuThermalAcousticConfig {
            c_b: invalid,
            ..Default::default()
        }
        .validate()
        .is_err());
    }
}

/// The actual per-entry pipeline layout must fit the baseline WGPU profile.
#[test]
fn thermal_pass_layouts_fit_the_baseline_device_limits() {
    use super::solver::PASS_BINDINGS;

    let expected: [(&str, &[u32]); 4] = [
        ("update_pressure", &[0, 1, 3, 5, 7, 9, 10, 11]),
        ("update_velocity_xy", &[0, 2, 3, 4, 5, 9, 11]),
        ("update_velocity_z", &[0, 6, 7, 9, 11]),
        ("update_thermal", &[8, 9, 10, 11]),
    ];
    assert_eq!(PASS_BINDINGS, expected);
    let limits = crate::gpu::device::minimal_compute_limits();
    for (_, bindings) in PASS_BINDINGS {
        let storage = bindings.iter().filter(|&&binding| binding != 11).count();
        assert!(storage <= limits.max_storage_buffers_per_shader_stage.unwrap() as usize);
        assert!(
            bindings.len()
                <= limits
                    .max_buffers_and_acceleration_structures_per_shader_stage
                    .unwrap() as usize
        );
    }
}

#[test]
fn permuted_dispatch_keeps_logical_axis_extents() {
    use super::solver::dispatch_groups;

    assert_eq!(dispatch_groups([11, 5, 10]), [3, 1, 2]);
    assert_eq!(dispatch_groups([8, 8, 4]), [1, 1, 1]);
    assert_eq!(dispatch_groups([9, 9, 5]), [2, 2, 2]);
    let device_max = 65_535;
    // The corresponding largest one-dimensional extents are unchanged.
    assert_eq!(dispatch_groups([8 * device_max, 1, 1]), [1, 1, device_max]);
    assert_eq!(dispatch_groups([1, 8 * device_max, 1]), [1, device_max, 1]);
    assert_eq!(dispatch_groups([1, 1, 4 * device_max]), [device_max, 1, 1]);
}

/// Physical-device qualification: no adapter skip is counted as success.
/// A uniform field removes spatial derivative effects, isolating the heating
/// and perfusion equations and checking that consecutive steps accumulate.
#[test]
#[ignore = "requires a GPU device"]
fn thermal_upload_step_readback_accumulates_pennes_sources() {
    use leto::Array3;

    let base = GpuThermalAcousticConfig {
        nx: 3,
        ny: 2,
        nz: 2,
        dt: 1e-7,
        c_ref: 1500.0,
        rho_ref: 1000.0,
        dc_dT: 0.0,
        drho_dT: 0.0,
        T_ref: 0.0,
        T_arterial: 0.0,
        alpha_thermal: 0.0,
        alpha_ac: 0.5,
        w_b: 0.0,
        Q_met: 0.0,
        c_p: 4000.0,
        c_b: 4000.0,
        ..Default::default()
    };
    for (config, pressure_pa) in [
        (base, 1.0e6_f32),
        (
            GpuThermalAcousticConfig {
                T_arterial: 10.0,
                w_b: 5.0,
                Q_met: 1.0e6,
                ..base
            },
            0.0,
        ),
    ] {
        let solver = GpuThermalAcousticSolver::new(config).expect("physical GPU required");
        let provider = solver.provider();
        let device = provider.context.device();
        let queue = provider.context.queue();
        let pressure = Array3::from_elem([3, 2, 2], pressure_pa);
        let zero = Array3::zeros([3, 2, 2]);
        solver
            .buffers()
            .upload_fields(queue, &pressure, &zero, &zero, &zero, &zero)
            .unwrap();

        let rho_cp = f64::from(config.rho_ref) * f64::from(config.c_p);
        let acoustic = 2.0 * f64::from(config.alpha_ac) * f64::from(pressure_pa).powi(2)
            / (f64::from(config.rho_ref) * f64::from(config.c_ref));
        let mut expected = 0.0;
        for _ in 0..3 {
            expected += f64::from(config.dt)
                * (f64::from(config.w_b)
                    * f64::from(config.c_b)
                    * (f64::from(config.T_arterial) - expected)
                    + f64::from(config.Q_met)
                    + acoustic)
                / rho_cp;
            solver.step().unwrap();
            let (p, u, t) =
                pollster::block_on(solver.buffers().download_fields(device, queue)).unwrap();
            assert!(p.iter().all(|&value| value == pressure_pa));
            assert!(u.iter().all(|&value| value == 0.0));
            for &value in t.iter() {
                assert!(
                    (f64::from(value) - expected).abs() <= 2e-5 * expected.abs(),
                    "thermal step: {value} K versus {expected} K"
                );
            }
        }
    }
}

#[test]
fn typed_temperature_boundary_converts_kelvin_and_celsius() {
    use aequitas::systems::si::quantities::ThermodynamicTemperature;
    use aequitas::systems::si::units::{DegreeCelsius, Kelvin};

    let t_ref = ThermodynamicTemperature::from_unit::<Kelvin>(310.15_f64);
    let t_art = ThermodynamicTemperature::from_unit::<Kelvin>(293.15_f64);
    let cfg = GpuThermalAcousticConfig::default().with_temperatures(t_ref, t_art);
    assert!((cfg.T_ref - 37.0).abs() < 1e-5, "got {}", cfg.T_ref);
    assert!(
        (cfg.T_arterial - 20.0).abs() < 1e-5,
        "got {}",
        cfg.T_arterial
    );
    assert!((cfg.reference_temperature().in_unit::<Kelvin>() - 310.15).abs() < 1e-4);
    assert!((cfg.arterial_temperature().in_unit::<Kelvin>() - 293.15).abs() < 1e-4);
    assert!(
        (cfg.reference_temperature()
            .in_affine_unit::<DegreeCelsius>()
            - 37.0)
            .abs()
            < 1e-5
    );

    let freezing = ThermodynamicTemperature::from_unit::<Kelvin>(273.15_f64);
    let cfg_zero = GpuThermalAcousticConfig::default().with_temperatures(freezing, t_ref);
    assert!((cfg_zero.T_ref - 0.0).abs() < 1e-5);
    assert!((cfg_zero.T_arterial - 37.0).abs() < 1e-5);
}
