//! Public-path tests for the conservative heterogeneous Pennes step.
//!
//! Every temperature here is synthetic. No scan and no patient-derived field
//! is loaded.

use super::*;
use aequitas::systems::si::quantities::{
    MassDensity, ReciprocalTime, SpecificHeatCapacity, ThermodynamicTemperature,
};
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_medium::HomogeneousMedium;
use kwavers_physics::thermal::diffusion::{
    harmonic_face_conductivity, BioheatParameters, HeterogeneousPennes, PennesBioheat,
};

fn bioheat_config(arterial: f64, perfusion_rate: f64) -> ThermalDiffusionConfig {
    ThermalDiffusionConfig {
        enable_bioheat: true,
        enable_hyperbolic: false,
        track_thermal_dose: false,
        spatial_order: 4,
        perfusion_rate: ReciprocalTime::from_base(perfusion_rate),
        arterial_temperature: ThermodynamicTemperature::from_base(arterial),
        ..ThermalDiffusionConfig::default()
    }
}

fn two_layer_analytic(i: usize, n: usize, mid: usize, spacing: f64) -> f64 {
    let (k1, k2) = (0.57, 0.32);
    let arterial = 310.0;
    let source_density = 1.0e6;
    let sink = 1.0e7;
    let flux = source_density * spacing;
    let last = arterial + source_density / sink;
    if i >= mid {
        let faces = (n - 1 - i) as f64;
        last + faces * flux * spacing / k2
    } else {
        let faces_left = (mid - 1 - i) as f64;
        let faces_right = (n - 1 - mid) as f64;
        let face = harmonic_face_conductivity(k1, k2);
        last + faces_left * flux * spacing / k1
            + flux * spacing / face
            + faces_right * flux * spacing / k2
    }
}

fn two_layer_medium(n: usize, mid: usize) -> HeterogeneousMedium {
    let mut medium = HeterogeneousMedium::new(n, 1, 1, false);
    for i in 0..n {
        let left = i < mid;
        medium.density[[i, 0, 0]] = 1_000.0;
        medium.specific_heat[[i, 0, 0]] = if left { 4_100.0 } else { 2_500.0 };
        medium.thermal_conductivity[[i, 0, 0]] = if left { 0.57 } else { 0.32 };
        medium.sound_speed[[i, 0, 0]] = 1_500.0;
    }
    medium
}

/// The public steady solve and the public explicit step both reproduce the
/// analytic two-layer interface temperature and a continuous flux.
#[test]
fn public_solver_matches_analytic_two_layer_flux() {
    let n = 24;
    let mid = 12;
    let spacing = 1.0e-4;
    let arterial = 310.0;
    let source_density = 1.0e6;
    let sink = 1.0e7;
    let (k1, k2) = (0.57, 0.32);
    let grid = Grid::new(n, 1, 1, spacing, spacing, spacing).expect("line grid");
    let medium = two_layer_medium(n, mid);
    let mut solver = ThermalDiffusionSolver::new(bioheat_config(arterial, 0.0), &grid);
    let mut perfusion = Array3::zeros([n, 1, 1]);
    perfusion[[n - 1, 0, 0]] = sink;
    solver
        .set_perfusion_coefficient(perfusion)
        .expect("non-negative perfusion");
    let heat_left = 1_000.0 * 4_100.0;
    let mut source = Array3::zeros([n, 1, 1]);
    // Solver source is K/s. Q [W/m³] = (K/s) · ρ c_p.
    source[[0, 0, 0]] = source_density / heat_left;

    solver
        .solve_steady(&medium, &grid, Some(source.view()))
        .expect("perfused bilayer is positive definite");
    let steady = solver.temperature().clone();
    let mut max_error = 0.0_f64;
    for i in 0..n {
        max_error =
            max_error.max((steady[[i, 0, 0]] - two_layer_analytic(i, n, mid, spacing)).abs());
    }
    assert!(
        max_error < 1.0e-8,
        "steady solve max |T - analytic| = {max_error:.3e}"
    );
    let flux = source_density * spacing;
    let interface = steady[[mid - 1, 0, 0]] - (flux / k1) * (spacing / 2.0);
    let interface_from_right = steady[[mid, 0, 0]] + (flux / k2) * (spacing / 2.0);
    let analytic_interface =
        two_layer_analytic(mid - 1, n, mid, spacing) - (flux / k1) * (spacing / 2.0);
    let interface_gap = (interface - interface_from_right).abs();
    let interface_error = (interface - analytic_interface).abs();
    assert!(
        interface_gap < 1.0e-8 && interface_error < 1.0e-8,
        "interface temperature {interface:.9} vs analytic {analytic_interface:.9}, side gap {interface_gap:.3e}"
    );
    let face = harmonic_face_conductivity(k1, k2);
    let numeric_flux = -face * (steady[[mid, 0, 0]] - steady[[mid - 1, 0, 0]]) / spacing;
    let flux_error = (numeric_flux / flux - 1.0).abs();
    assert!(
        flux_error < 1.0e-8,
        "interface flux relative error {flux_error:.3e} (got {numeric_flux}, expected {flux})"
    );

    // The explicit public step leaves the analytic field fixed.
    let mut analytic = Array3::zeros([n, 1, 1]);
    for i in 0..n {
        analytic[[i, 0, 0]] = two_layer_analytic(i, n, mid, spacing);
    }
    solver.set_temperature(analytic.clone());
    let dt = 0.5
        * solver
            .explicit_stable_dt(&medium, &grid)
            .expect("stable step");
    solver
        .update(&medium, &grid, Time::from_base(dt), Some(source.view()))
        .expect("explicit public step");
    let mut drift = 0.0_f64;
    for i in 0..n {
        drift = drift.max((solver.temperature()[[i, 0, 0]] - analytic[[i, 0, 0]]).abs());
    }
    assert!(
        drift < 1.0e-9,
        "explicit update drifted from the analytic field by {drift:.3e}"
    );

    // And a cold start of that same update approaches the analytic profile.
    solver.set_temperature(Array3::from_elem([n, 1, 1], arterial));
    for _ in 0..30_000 {
        solver
            .update(&medium, &grid, Time::from_base(dt), Some(source.view()))
            .expect("march");
    }
    let mut marched = 0.0_f64;
    for i in 0..n {
        marched = marched
            .max((solver.temperature()[[i, 0, 0]] - two_layer_analytic(i, n, mid, spacing)).abs());
    }
    assert!(
        marched < 1.0e-5,
        "explicit march max |T - analytic| = {marched:.3e} after 30000 steps of dt {dt:.3e}"
    );
}

/// Stored-energy change through `ThermalDiffusionSolver::update` equals
/// sources minus the perfusion sink minus the (zero) adiabatic boundary flux.
#[test]
fn public_update_conserves_heat_across_a_conductivity_jump() {
    let shape = [6, 4, 3];
    let spacing = 1.0e-3;
    let arterial = 310.0;
    let [nx, ny, nz] = shape;
    let grid = Grid::new(nx, ny, nz, spacing, spacing, spacing).expect("cube grid");
    let mut medium = HeterogeneousMedium::new(nx, ny, nz, false);
    let mut perfusion = Array3::zeros(shape);
    let mut rho_cp = Array3::zeros(shape);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let bone = i >= 3;
                medium.density[[i, j, k]] = if bone { 1_900.0 } else { 1_040.0 };
                medium.specific_heat[[i, j, k]] = if bone { 1_300.0 } else { 3_600.0 };
                medium.thermal_conductivity[[i, j, k]] = if bone { 0.32 } else { 0.51 };
                medium.sound_speed[[i, j, k]] = 1_500.0;
                rho_cp[[i, j, k]] = medium.density[[i, j, k]] * medium.specific_heat[[i, j, k]];
                // i == 0 is the unperfused water / CSF stand-in.
                perfusion[[i, j, k]] = if i == 0 { 0.0 } else { 8.0e3 };
            }
        }
    }
    let mut solver = ThermalDiffusionSolver::new(bioheat_config(arterial, 1.0), &grid);
    // The scalar rate is deliberately nonzero. The field must replace it,
    // otherwise the unperfused face would sink heat.
    solver
        .set_perfusion_coefficient(perfusion.clone())
        .expect("perfusion field");
    let mut temperature = Array3::from_elem(shape, arterial);
    temperature[[1, 1, 1]] = arterial + 0.8;
    solver.set_temperature(temperature.clone());
    let mut source = Array3::zeros(shape);
    let rate = 1.0e-3;
    source[[2, 2, 1]] = rate;
    let dt = 0.25
        * solver
            .explicit_stable_dt(&medium, &grid)
            .expect("stable step");
    let dv = spacing.powi(3);
    let mut budget = 0.0;
    let mut scale = 0.0;
    let initial = energy_of(&temperature, &rho_cp, arterial, dv);
    for _ in 0..100 {
        let sink = sink_of(solver.temperature(), &perfusion, arterial, dv);
        let source_power = rate * rho_cp[[2, 2, 1]] * dv;
        let boundary_power = 0.0;
        budget += dt * (source_power - sink - boundary_power);
        scale += dt * source_power.abs();
        solver
            .update(&medium, &grid, Time::from_base(dt), Some(source.view()))
            .expect("conserving update");
    }
    let final_energy = energy_of(solver.temperature(), &rho_cp, arterial, dv);
    let relative = (final_energy - initial - budget).abs() / scale;
    assert!(
        relative < 1.0e-10,
        "public-step heat-balance relative defect {relative:.3e}"
    );
}

/// One public explicit step on a uniform medium matches [`PennesBioheat`]
/// fed a second-order Laplacian, including when `spatial_order` is 4.
#[test]
fn public_update_matches_scalar_pennes_on_a_uniform_medium() {
    let grid = Grid::new(5, 5, 5, 1.0e-3, 1.0e-3, 1.0e-3).expect("cube grid");
    let mut medium = HomogeneousMedium::from_minimal(1_000.0, 1_500.0, &grid);
    medium
        .set_thermal_properties(0.5, 3_600.0)
        .expect("water-like conductivity and heat capacity");
    let arterial = 310.0;
    let perfusion_rate = 5.0e-4;
    let blood_density = 1_060.0;
    let blood_cp = 3_617.0;
    let mut solver = ThermalDiffusionSolver::new(
        ThermalDiffusionConfig {
            blood_density: MassDensity::from_base(blood_density),
            blood_specific_heat: SpecificHeatCapacity::from_base(blood_cp),
            ..bioheat_config(arterial, perfusion_rate)
        },
        &grid,
    );
    let mut initial = Array3::zeros([5, 5, 5]);
    for i in 0..5 {
        for j in 0..5 {
            for k in 0..5 {
                let x = i as f64 - 2.0;
                let y = j as f64 - 2.0;
                let z = k as f64 - 2.0;
                initial[[i, j, k]] = arterial + 0.15 * x + 0.05 * y * y + 0.02 * z * z;
            }
        }
    }
    solver.set_temperature(initial.clone());
    let mut source = Array3::zeros([5, 5, 5]);
    source[[2, 2, 2]] = 4.0e-4;
    let mut laplacian = Array3::zeros([5, 5, 5]);
    let h2 = 1.0e-6;
    for i in 1..4 {
        for j in 1..4 {
            for k in 1..4 {
                let center = initial[[i, j, k]];
                laplacian[[i, j, k]] = (initial[[i + 1, j, k]]
                    + initial[[i - 1, j, k]]
                    + initial[[i, j + 1, k]]
                    + initial[[i, j - 1, k]]
                    + initial[[i, j, k + 1]]
                    + initial[[i, j, k - 1]]
                    - 6.0 * center)
                    / h2;
            }
        }
    }
    let mut reference = initial;
    PennesBioheat::new(BioheatParameters {
        perfusion_rate: ReciprocalTime::from_base(perfusion_rate),
        blood_density: MassDensity::from_base(blood_density),
        blood_specific_heat: SpecificHeatCapacity::from_base(blood_cp),
        arterial_temperature: ThermodynamicTemperature::from_base(arterial),
    })
    .update(
        &mut reference,
        &laplacian,
        Some(source.view()),
        &medium,
        &grid,
        Time::from_base(0.05),
    )
    .expect("scalar Pennes update");
    solver
        .update(&medium, &grid, Time::from_base(0.05), Some(source.view()))
        .expect("public bioheat update");
    let mut max_error = 0.0_f64;
    for i in 1..4 {
        for j in 1..4 {
            for k in 1..4 {
                max_error =
                    max_error.max((solver.temperature()[[i, j, k]] - reference[[i, j, k]]).abs());
            }
        }
    }
    assert!(
        max_error < 1.0e-12,
        "uniform-medium interior mismatch vs PennesBioheat is {max_error:.3e}"
    );
}

/// Unequal heat capacities: CG sees the symmetric mass matrix, not `C⁻¹(C/Δt + K)`.
#[test]
fn implicit_step_keeps_cg_symmetric_when_heat_capacities_differ() {
    let shape = [2, 2, 2];
    let spacing = 1.0e-3;
    let arterial = 310.0;
    let dt = 0.02;
    let grid = Grid::new(2, 2, 2, spacing, spacing, spacing).expect("cube");
    let mut medium = HeterogeneousMedium::new(2, 2, 2, false);
    let mut rho_cp = Array3::zeros(shape);
    let mut conductivity = Array3::zeros(shape);
    let mut perfusion = Array3::from_elem(shape, 1.0e3);
    perfusion[[0, 0, 0]] = 0.0;
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                let odd = (i + j + k) % 2 == 1;
                medium.density[[i, j, k]] = 1_000.0;
                medium.specific_heat[[i, j, k]] = if odd { 4_000.0 } else { 1_000.0 };
                medium.thermal_conductivity[[i, j, k]] = if i == 0 { 0.40 } else { 0.80 };
                medium.sound_speed[[i, j, k]] = 1_500.0;
                rho_cp[[i, j, k]] = 1_000.0 * medium.specific_heat[[i, j, k]];
                conductivity[[i, j, k]] = medium.thermal_conductivity[[i, j, k]];
            }
        }
    }
    let operator = HeterogeneousPennes::new(
        rho_cp.clone(),
        conductivity,
        perfusion.clone(),
        arterial,
        [spacing, spacing, spacing],
    )
    .expect("cube operator");
    let n = operator.len();
    let mut columns = vec![vec![0.0; n]; n];
    let mut scaled_gap = 0.0_f64;
    let mut symmetric_gap = 0.0_f64;
    for column in 0..n {
        let mut basis = vec![0.0; n];
        basis[column] = 1.0;
        operator
            .apply_backward_euler(&basis, &mut columns[column], dt)
            .expect("mass-matrix column");
    }
    for row in 0..n {
        for column in 0..n {
            symmetric_gap = symmetric_gap.max((columns[column][row] - columns[row][column]).abs());
            let (ri, rj, rk) = decode(row);
            let (ci, cj, ck) = decode(column);
            let scaled_row = columns[column][row] / rho_cp[[ri, rj, rk]];
            let scaled_col = columns[row][column] / rho_cp[[ci, cj, ck]];
            scaled_gap = scaled_gap.max((scaled_row - scaled_col).abs());
        }
    }
    assert!(
        symmetric_gap == 0.0,
        "mass-matrix operator passed to CG is asymmetric by {symmetric_gap:.3e}"
    );
    assert!(
        scaled_gap > 1.0e-3,
        "row division by unequal heat capacity should break symmetry, gap {scaled_gap:.3e}"
    );

    let mut temperature = Array3::from_elem(shape, arterial);
    temperature[[0, 0, 1]] = arterial + 0.4;
    temperature[[1, 1, 0]] = arterial + 0.2;
    let mut source = Array3::zeros(shape);
    source[[1, 0, 1]] = 2.0e-4;
    let mut rhs = vec![0.0; n];
    operator
        .write_backward_euler_rhs(&temperature, dt, &mut rhs, |i, j, k, heat| {
            source[[i, j, k]] * heat
        })
        .expect("rhs");
    let direct = solve_dense(&columns, rhs.clone());
    let mut solver = ThermalDiffusionSolver::new(bioheat_config(arterial, 0.0), &grid);
    solver
        .set_perfusion_coefficient(perfusion)
        .expect("perfusion");
    solver.set_temperature(temperature);
    solver
        .step_implicit(&medium, &grid, Time::from_base(dt), Some(source.view()))
        .expect("implicit public step");
    let mut max_error = 0.0_f64;
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                let flat = ((i * 2) + j) * 2 + k;
                let got = solver.temperature()[[i, j, k]];
                let expected = arterial + direct[flat];
                max_error = max_error.max((got - expected).abs());
            }
        }
    }
    assert!(
        max_error < 1.0e-8,
        "implicit CG vs dense symmetric solve max error {max_error:.3e}"
    );

    let mut image = vec![0.0; n];
    let mut theta_new = vec![0.0; n];
    operator
        .pack_excess(solver.temperature(), &mut theta_new)
        .expect("pack solution");
    operator
        .apply_backward_euler(&theta_new, &mut image, dt)
        .expect("residual operator");
    let mut residual = 0.0_f64;
    let mut rhs_scale = 0.0_f64;
    for (got, expected) in image.iter().zip(rhs.iter()) {
        residual = residual.max((got - expected).abs());
        rhs_scale = rhs_scale.max(expected.abs());
    }
    let relative_residual = residual / rhs_scale.max(1.0);
    assert!(
        relative_residual < 1.0e-9,
        "symmetric backward-Euler relative residual {relative_residual:.3e} (absolute {residual:.3e})"
    );
}

fn decode(index: usize) -> (usize, usize, usize) {
    (index / 4, (index / 2) % 2, index % 2)
}

fn energy_of(temperature: &Array3<f64>, rho_cp: &Array3<f64>, arterial: f64, dv: f64) -> f64 {
    let [nx, ny, nz] = temperature.shape();
    let mut total = 0.0;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                total += rho_cp[[i, j, k]] * (temperature[[i, j, k]] - arterial) * dv;
            }
        }
    }
    total
}

fn sink_of(temperature: &Array3<f64>, perfusion: &Array3<f64>, arterial: f64, dv: f64) -> f64 {
    let [nx, ny, nz] = temperature.shape();
    let mut total = 0.0;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                total += perfusion[[i, j, k]] * (temperature[[i, j, k]] - arterial) * dv;
            }
        }
    }
    total
}

/// Dense partial-pivot solve of `A x = b`. `columns[j][i]` is `A_ij`.
fn solve_dense(columns: &[Vec<f64>], mut rhs: Vec<f64>) -> Vec<f64> {
    let n = rhs.len();
    let mut matrix = vec![vec![0.0; n]; n];
    for row in 0..n {
        for column in 0..n {
            matrix[row][column] = columns[column][row];
        }
    }
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if matrix[row][col].abs() > matrix[pivot][col].abs() {
                pivot = row;
            }
        }
        matrix.swap(col, pivot);
        rhs.swap(col, pivot);
        let diag = matrix[col][col];
        for row in col + 1..n {
            let factor = matrix[row][col] / diag;
            for k in col..n {
                matrix[row][k] -= factor * matrix[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = rhs[row];
        for col in row + 1..n {
            sum -= matrix[row][col] * solution[col];
        }
        solution[row] = sum / matrix[row][row];
    }
    solution
}
