use super::*;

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
