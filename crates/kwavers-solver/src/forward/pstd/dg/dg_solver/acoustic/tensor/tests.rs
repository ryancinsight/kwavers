use super::*;
use crate::forward::pstd::dg::{DGConfig, DgBoundaryCondition};
use kwavers_grid::Grid;
use std::sync::Arc;

fn make_solver(nx: usize, ny: usize, nz: usize) -> DGSolver {
    make_solver_with_order(nx, ny, nz, 1)
}

fn make_solver_with_order(nx: usize, ny: usize, nz: usize, polynomial_order: usize) -> DGSolver {
    make_solver_with_boundaries(
        nx,
        ny,
        nz,
        polynomial_order,
        [DgBoundaryCondition::Periodic; 3],
    )
}

fn make_solver_with_boundaries(
    nx: usize,
    ny: usize,
    nz: usize,
    polynomial_order: usize,
    boundary_conditions: [DgBoundaryCondition; 3],
) -> DGSolver {
    let grid = Arc::new(Grid::new(nx, ny, nz, 0.5, 0.75, 1.25).unwrap());
    let config = DGConfig {
        polynomial_order,
        sound_speed: 2.0,
        boundary_conditions,
        ..DGConfig::default()
    };
    DGSolver::new(config, grid).unwrap()
}

fn weighted_rate(solver: &DGSolver, rhs: &Array3<f64>, var: usize) -> f64 {
    let topology = DgTopology::from_grid(&solver.grid, solver.n_nodes).unwrap();
    let mut rate = 0.0;
    for elem in 0..topology.n_elements {
        for node in 0..topology.nodes_per_element {
            rate += topology.node_weight(node, &solver.weights) * rhs[[elem, node, var]];
        }
    }
    rate
}

#[test]
fn constant_2d_acoustic_state_has_zero_rhs() {
    let solver = make_solver(4, 4, 1);
    let state =
        Array3::from_shape_fn(
            solver.acoustic_tensor_state_shape().unwrap(),
            |[_, _, v]| match v {
                ACOUSTIC_PRESSURE_VAR => 2.0,
                ACOUSTIC_VELOCITY_X_VAR => 0.25,
                ACOUSTIC_VELOCITY_Y_VAR => -0.5,
                _ => 0.0,
            },
        );
    let mut rhs = Array3::zeros(state.shape());

    solver
        .compute_acoustic_tensor_rhs_into(&state, 1.25, &mut rhs)
        .unwrap();

    for &value in rhs.iter() {
        assert!(value.abs() < 1.0e-12);
    }
}

#[test]
fn tensor_2d_acoustic_rhs_preserves_component_masses() {
    let solver = make_solver(4, 4, 1);
    let state = Array3::from_shape_fn(solver.acoustic_tensor_state_shape().unwrap(), |[e, n, v]| {
        (0.3 * e as f64 + 0.7 * n as f64 + 0.2 * v as f64).sin()
    });
    let mut rhs = Array3::zeros(state.shape());

    solver
        .compute_acoustic_tensor_rhs_into(&state, 1.25, &mut rhs)
        .unwrap();

    for var in [
        ACOUSTIC_PRESSURE_VAR,
        ACOUSTIC_VELOCITY_X_VAR,
        ACOUSTIC_VELOCITY_Y_VAR,
    ] {
        let rate = weighted_rate(&solver, &rhs, var);
        assert!(
            rate.abs() < 1.0e-10,
            "2D acoustic DG must conserve weighted component mass for var {var}; rate={rate:e}"
        );
    }
}

#[test]
fn tensor_3d_acoustic_rhs_preserves_component_masses() {
    let solver = make_solver(4, 4, 4);
    let state = Array3::from_shape_fn(solver.acoustic_tensor_state_shape().unwrap(), |[e, n, v]| {
        (0.2 * e as f64 + 0.5 * n as f64 + 0.11 * v as f64).cos()
    });
    let mut rhs = Array3::zeros(state.shape());

    solver
        .compute_acoustic_tensor_rhs_into(&state, 1.25, &mut rhs)
        .unwrap();

    for var in 0..ACOUSTIC_VARIABLES {
        let rate = weighted_rate(&solver, &rhs, var);
        assert!(
            rate.abs() < 1.0e-10,
            "3D acoustic DG must conserve weighted component mass for var {var}; rate={rate:e}"
        );
    }
}

#[test]
fn tensor_absorbing_characteristic_boundary_preserves_outgoing_characteristic() {
    let impedance = 3.0;
    let amplitude = 2.0;
    let right_going = boundary::NormalState {
        pressure: amplitude,
        velocity_normal: amplitude / impedance,
    };
    let left_going = boundary::NormalState {
        pressure: amplitude,
        velocity_normal: -amplitude / impedance,
    };

    let preserved_right =
        boundary::absorbing_characteristic_external_state(right_going, impedance, true);
    assert!((preserved_right.pressure - right_going.pressure).abs() < 1.0e-12);
    assert!((preserved_right.velocity_normal - right_going.velocity_normal).abs() < 1.0e-12);

    let rejected_right =
        boundary::absorbing_characteristic_external_state(right_going, impedance, false);
    assert!(rejected_right.pressure.abs() < 1.0e-12);
    assert!(rejected_right.velocity_normal.abs() < 1.0e-12);

    let preserved_left =
        boundary::absorbing_characteristic_external_state(left_going, impedance, false);
    assert!((preserved_left.pressure - left_going.pressure).abs() < 1.0e-12);
    assert!((preserved_left.velocity_normal - left_going.velocity_normal).abs() < 1.0e-12);

    let rejected_left =
        boundary::absorbing_characteristic_external_state(left_going, impedance, true);
    assert!(rejected_left.pressure.abs() < 1.0e-12);
    assert!(rejected_left.velocity_normal.abs() < 1.0e-12);
}

#[test]
fn tensor_absorbing_boundary_replaces_periodic_exterior_face_state() {
    let periodic = make_solver_with_boundaries(2, 1, 1, 1, [DgBoundaryCondition::Periodic; 3]);
    let absorbing = make_solver_with_boundaries(
        2,
        1,
        1,
        1,
        [DgBoundaryCondition::AbsorbingCharacteristic; 3],
    );
    let state = Array3::from_shape_fn(
        periodic.acoustic_tensor_state_shape().unwrap(),
        |[_, _, var]| {
            if var == ACOUSTIC_PRESSURE_VAR {
                1.0
            } else {
                0.0
            }
        },
    );
    let mut rhs_periodic = Array3::zeros(state.shape());
    let mut rhs_absorbing = Array3::zeros(state.shape());

    periodic
        .compute_acoustic_tensor_rhs_into(&state, 1.25, &mut rhs_periodic)
        .unwrap();
    absorbing
        .compute_acoustic_tensor_rhs_into(&state, 1.25, &mut rhs_absorbing)
        .unwrap();

    let periodic_norm = rhs_periodic.iter().map(|value| value.abs()).sum::<f64>();
    assert!(
        periodic_norm < 1.0e-12,
        "constant state must remain an exact periodic DG null mode; norm={periodic_norm:e}"
    );

    let absorbing_norm = rhs_absorbing.iter().map(|value| value.abs()).sum::<f64>();
    assert!(
        absorbing_norm > 1.0e-6,
        "absorbing boundary must replace periodic wraparound exterior states; norm={absorbing_norm:e}"
    );
}

#[test]
fn tensor_axis_boundary_policy_preserves_periodic_invariant_axis() {
    let periodic_z = make_solver_with_boundaries(
        1,
        1,
        2,
        1,
        [
            DgBoundaryCondition::AbsorbingCharacteristic,
            DgBoundaryCondition::AbsorbingCharacteristic,
            DgBoundaryCondition::Periodic,
        ],
    );
    let absorbing_z = make_solver_with_boundaries(
        1,
        1,
        2,
        1,
        [
            DgBoundaryCondition::Periodic,
            DgBoundaryCondition::Periodic,
            DgBoundaryCondition::AbsorbingCharacteristic,
        ],
    );
    let state = Array3::from_shape_fn(
        periodic_z.acoustic_tensor_state_shape().unwrap(),
        |[_, _, var]| {
            if var == ACOUSTIC_PRESSURE_VAR {
                1.0
            } else {
                0.0
            }
        },
    );
    let mut rhs_periodic_z = Array3::zeros(state.shape());
    let mut rhs_absorbing_z = Array3::zeros(state.shape());

    periodic_z
        .compute_acoustic_tensor_rhs_into(&state, 1.25, &mut rhs_periodic_z)
        .unwrap();
    absorbing_z
        .compute_acoustic_tensor_rhs_into(&state, 1.25, &mut rhs_absorbing_z)
        .unwrap();

    let periodic_z_norm = rhs_periodic_z.iter().map(|value| value.abs()).sum::<f64>();
    assert!(
        periodic_z_norm < 1.0e-12,
        "periodic z axis must preserve a z-invariant constant state; norm={periodic_z_norm:e}"
    );

    let absorbing_z_norm = rhs_absorbing_z.iter().map(|value| value.abs()).sum::<f64>();
    assert!(
        absorbing_z_norm > 1.0e-6,
        "absorbing z axis must not be silently ignored on an active z-only grid; norm={absorbing_z_norm:e}"
    );
}

#[test]
fn tensor_acoustic_step_preserves_constant_state() {
    let solver = make_solver(4, 4, 4);
    let mut state = Array3::from_elem(solver.acoustic_tensor_state_shape().unwrap(), 0.125_f64);
    let mut workspace =
        AcousticDgTensorWorkspace::new((state.shape()[0], state.shape()[1], state.shape()[2]));

    solver
        .step_acoustic_tensor_ssp_rk3(&mut state, 1.25, 0.01, &mut workspace)
        .unwrap();

    for &value in state.iter() {
        assert!((value - 0.125).abs() < 1.0e-12);
    }
}

#[test]
fn tensor_uniform_projection_evaluates_gll_polynomial_on_grid_coordinates() {
    let solver = make_solver(4, 4, 1);
    let topology = DgTopology::from_grid(&solver.grid, solver.n_nodes).unwrap();
    let mut state = Array3::zeros(solver.acoustic_tensor_state_shape().unwrap());
    for elem in 0..topology.n_elements {
        let elem_coords = topology.element_coords(elem);
        for node in 0..topology.nodes_per_element {
            let node_coords = topology.node_coords(node);
            let x = dg_physical_coordinate(&solver, elem_coords[0], node_coords[0], 0);
            let y = dg_physical_coordinate(&solver, elem_coords[1], node_coords[1], 1);
            state[[elem, node, ACOUSTIC_PRESSURE_VAR]] = 1.0 + 2.0 * x - 0.5 * y;
        }
    }
    let mut pressure = Array3::zeros((solver.grid.nx, solver.grid.ny, solver.grid.nz));

    solver
        .project_acoustic_tensor_pressure_to_uniform_grid(&state, &mut pressure)
        .unwrap();

    for i in 0..solver.grid.nx {
        for j in 0..solver.grid.ny {
            let x = i as f64 * solver.grid.dx;
            let y = j as f64 * solver.grid.dy;
            let expected = 1.0 + 2.0 * x - 0.5 * y;
            let error = (pressure[[i, j, 0]] - expected).abs();
            assert!(
                error < 1.0e-12,
                "uniform projection must reproduce affine fields at ({i},{j}); error={error:e}"
            );
        }
    }
}

#[test]
fn uniform_basis_pattern_repeats_across_elements() {
    // The projection stores one basis pattern per local position and relies on
    // that pattern being identical in every element: the element is derived
    // arithmetically and the basis is read from `index % n_nodes`. If the two
    // diverged, the stored-once layout would return the wrong basis for every
    // element but the first.
    let solver = make_solver_with_order(24, 24, 1, 3);
    let basis = super::projection::AxisBasis::new(&solver);
    let n_nodes = solver.n_nodes;
    for local in 0..n_nodes {
        for axis_node in 0..n_nodes {
            let first = basis.at(local, axis_node);
            for element in 1..(solver.grid.nx / n_nodes) {
                let twin = basis.at(element * n_nodes + local, axis_node);
                assert_eq!(
                    first.to_bits(),
                    twin.to_bits(),
                    "basis at local {local}, node {axis_node} changed in element {element}"
                );
            }
        }
    }
}

#[test]
fn tensor_uniform_field_projection_agrees_with_the_single_field_projection() {
    // The fields entry point computes one weight set per grid point and applies
    // it to four variables; the single-field entry point computes the same set
    // for one. They must agree exactly, or the shared weights changed an answer
    // rather than only its cost.
    let solver = make_solver_with_order(8, 8, 4, 3);
    let topology = DgTopology::from_grid(&solver.grid, solver.n_nodes).unwrap();
    let mut state = Array3::zeros(solver.acoustic_tensor_state_shape().unwrap());
    for elem in 0..topology.n_elements {
        for node in 0..topology.nodes_per_element {
            for var in 0..4 {
                state[[elem, node, var]] =
                    (0.37 * elem as f64 + 0.61 * node as f64 + 0.19 * var as f64).sin();
            }
        }
    }

    let shape = (solver.grid.nx, solver.grid.ny, solver.grid.nz);
    let mut alone = Array3::zeros(shape);
    solver
        .project_acoustic_tensor_pressure_to_uniform_grid(&state, &mut alone)
        .unwrap();

    let mut pressure = Array3::zeros(shape);
    let mut ux = Array3::zeros(shape);
    let mut uy = Array3::zeros(shape);
    let mut uz = Array3::zeros(shape);
    solver
        .project_acoustic_tensor_fields_to_uniform_grid(
            &state,
            &mut pressure,
            &mut ux,
            &mut uy,
            &mut uz,
        )
        .unwrap();

    for index in 0..alone.len() {
        let single = alone.as_slice().unwrap()[index];
        let shared = pressure.as_slice().unwrap()[index];
        assert_eq!(
            single.to_bits(),
            shared.to_bits(),
            "the fields projection changed the pressure answer at flat index {index}"
        );
    }
    for variable in [&ux, &uy, &uz] {
        assert!(variable.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn tensor_weak_cell_source_weights_conserve_reference_cell_measure() {
    let solver = make_solver_with_order(8, 8, 1, 3);
    let topology = DgTopology::from_grid(&solver.grid, solver.n_nodes).unwrap();
    let sources = solver
        .acoustic_tensor_cell_source_weights([5, 6, 0])
        .unwrap();

    assert_eq!((sources.len()), topology.nodes_per_element);
    let reference_measure = sources.iter().fold(0.0, |sum, source| {
        sum + topology.node_weight(source.node, &solver.weights) * source.weight
    });
    let expected = (2.0 / solver.n_nodes as f64).powi(topology.active_dim as i32);
    assert!(
        (reference_measure - expected).abs() < 1.0e-12,
        "weak source weights must integrate one uniform cell; got {reference_measure:e}, expected {expected:e}"
    );
}

#[test]
fn tensor_ssp_rk3_source_callback_uses_stage_times() {
    let solver = make_solver(4, 4, 1);
    let mut state = Array3::zeros(solver.acoustic_tensor_state_shape().unwrap());
    let mut workspace =
        AcousticDgTensorWorkspace::new((state.shape()[0], state.shape()[1], state.shape()[2]));
    let t0 = 2.0;
    let dt = 0.1;

    solver
        .step_acoustic_tensor_ssp_rk3_with_source(
            &mut state,
            1.25,
            dt,
            &mut workspace,
            t0,
            |stage_t, rhs| {
                for elem in 0..rhs.shape()[0] {
                    for node in 0..rhs.shape()[1] {
                        rhs[[elem, node, ACOUSTIC_PRESSURE_VAR]] += stage_t;
                    }
                }
            },
        )
        .unwrap();

    let expected = t0 * dt + 0.5 * dt * dt;
    for &value in state
        .index_axis::<2>(2, ACOUSTIC_PRESSURE_VAR)
        .expect("invariant: pressure var index within acoustic state rank")
        .iter()
    {
        assert!(
            (value - expected).abs() < 1.0e-12,
            "stage-time source integration mismatch: got {value:e}, expected {expected:e}"
        );
    }
}

/// Build a solver on the fixed unit interval with `n_elements` elements, so
/// refining the element count halves the element size on the same domain.
fn make_interval_solver(n_elements: usize, polynomial_order: usize) -> DGSolver {
    let n_nodes = polynomial_order + 1;
    let nx = n_elements * n_nodes;
    let grid = Arc::new(Grid::new(nx, 1, 1, 1.0 / nx as f64, 1.0, 1.0).unwrap());
    let config = DGConfig {
        polynomial_order,
        sound_speed: 2.0,
        boundary_conditions: [DgBoundaryCondition::Periodic; 3],
        ..DGConfig::default()
    };
    DGSolver::new(config, grid).unwrap()
}

/// Max nodal error of `assign_acoustic_tensor_pressure_from_grid` for
/// `f(x) = sin(2πx)` on the unit interval: the state value at each GLL node
/// against `f` at that node's physical position.
fn grid_assignment_max_error(solver: &DGSolver) -> f64 {
    let topology = DgTopology::from_grid(&solver.grid, solver.n_nodes).unwrap();
    let mut pressure = Array3::zeros((solver.grid.nx, 1, 1));
    for i in 0..solver.grid.nx {
        let x = i as f64 * solver.grid.dx;
        pressure[[i, 0, 0]] = (2.0 * std::f64::consts::PI * x).sin();
    }
    let mut state = Array3::zeros(solver.acoustic_tensor_state_shape().unwrap());
    solver
        .assign_acoustic_tensor_pressure_from_grid(&pressure, &mut state)
        .unwrap();

    let mut max_error = 0.0_f64;
    for elem in 0..topology.n_elements {
        let elem_coords = topology.element_coords(elem);
        for node in 0..topology.nodes_per_element {
            let node_coords = topology.node_coords(node);
            let x = dg_physical_coordinate(solver, elem_coords[0], node_coords[0], 0);
            let expected = (2.0 * std::f64::consts::PI * x).sin();
            let error = (state[[elem, node, ACOUSTIC_PRESSURE_VAR]] - expected).abs();
            max_error = max_error.max(error);
        }
    }
    max_error
}

#[test]
fn grid_to_dg_assignment_converges_at_order_p_plus_1() {
    // Assigning grid samples to GLL nodes is polynomial interpolation of
    // degree p inside each element, so its error must fall as h^(p+1).
    // Copying the sample at the same ordinal position instead evaluates the
    // field at the uniform point's position, an O(h) error that caps the
    // observed rate near 1 for every order.
    for order in [1_usize, 2, 3] {
        // 8 -> 16 elements: at 4 -> 8 the max-error node is still
        // preasymptotic (observed rates 1.56/2.58/3.59); from 8 on the rates
        // sit within 0.1 of p + 1.
        let coarse = grid_assignment_max_error(&make_interval_solver(8, order));
        let fine = grid_assignment_max_error(&make_interval_solver(16, order));
        let rate = (coarse / fine).log2();
        assert!(
            rate >= order as f64 + 0.7,
            "grid->DG assignment at order {order} must converge at order {}; \
             coarse={coarse:e}, fine={fine:e}, observed rate={rate:.3}",
            order + 1
        );
    }
}

#[test]
fn grid_to_dg_assignment_reproduces_polynomials_up_to_degree_p() {
    // Interpolation of degree p reproduces polynomials of degree <= p
    // exactly at the nodes; an ordinal copy does not, because the GLL node
    // positions differ from the uniform sample positions.
    for order in [1_usize, 2, 3] {
        let solver = make_interval_solver(3, order);
        let topology = DgTopology::from_grid(&solver.grid, solver.n_nodes).unwrap();
        let field = |x: f64| {
            let mut value = 0.0;
            for degree in 0..=order {
                value += (degree + 1) as f64 * x.powi(degree as i32);
            }
            value
        };
        let mut pressure = Array3::zeros((solver.grid.nx, 1, 1));
        for i in 0..solver.grid.nx {
            pressure[[i, 0, 0]] = field(i as f64 * solver.grid.dx);
        }
        let mut state = Array3::zeros(solver.acoustic_tensor_state_shape().unwrap());
        solver
            .assign_acoustic_tensor_pressure_from_grid(&pressure, &mut state)
            .unwrap();

        for elem in 0..topology.n_elements {
            let elem_coords = topology.element_coords(elem);
            for node in 0..topology.nodes_per_element {
                let node_coords = topology.node_coords(node);
                let x = dg_physical_coordinate(&solver, elem_coords[0], node_coords[0], 0);
                let error = (state[[elem, node, ACOUSTIC_PRESSURE_VAR]] - field(x)).abs();
                assert!(
                    error < 1.0e-10,
                    "assignment at order {order} must reproduce degree-{order} polynomials \
                     at node ({elem},{node}); error={error:e}"
                );
            }
        }
    }
}

#[test]
fn tensor_grid_projection_evaluates_gll_polynomial_on_grid_coordinates() {
    // The non-uniform entry point must agree with the geometry-consistent
    // projection: an affine field stored at GLL nodes evaluates to the same
    // affine field at uniform grid coordinates. An ordinal copy instead
    // reports each node's value at the grid point with the same ordinal.
    let solver = make_solver(4, 4, 1);
    let topology = DgTopology::from_grid(&solver.grid, solver.n_nodes).unwrap();
    let mut state = Array3::zeros(solver.acoustic_tensor_state_shape().unwrap());
    for elem in 0..topology.n_elements {
        let elem_coords = topology.element_coords(elem);
        for node in 0..topology.nodes_per_element {
            let node_coords = topology.node_coords(node);
            let x = dg_physical_coordinate(&solver, elem_coords[0], node_coords[0], 0);
            let y = dg_physical_coordinate(&solver, elem_coords[1], node_coords[1], 1);
            state[[elem, node, ACOUSTIC_PRESSURE_VAR]] = 1.0 + 2.0 * x - 0.5 * y;
        }
    }
    let mut pressure = Array3::zeros((solver.grid.nx, solver.grid.ny, solver.grid.nz));

    solver
        .project_acoustic_tensor_pressure_to_grid(&state, &mut pressure)
        .unwrap();

    for i in 0..solver.grid.nx {
        for j in 0..solver.grid.ny {
            let x = i as f64 * solver.grid.dx;
            let y = j as f64 * solver.grid.dy;
            let expected = 1.0 + 2.0 * x - 0.5 * y;
            let error = (pressure[[i, j, 0]] - expected).abs();
            assert!(
                error < 1.0e-12,
                "grid projection must reproduce affine fields at ({i},{j}); error={error:e}"
            );
        }
    }
}

fn dg_physical_coordinate(
    solver: &DGSolver,
    element_index: usize,
    node_index: usize,
    axis: usize,
) -> f64 {
    let spacing = [solver.grid.dx, solver.grid.dy, solver.grid.dz][axis];
    let element_span = solver.n_nodes as f64 * spacing;
    element_index as f64 * element_span + 0.5 * (solver.xi_nodes[node_index] + 1.0) * element_span
}
