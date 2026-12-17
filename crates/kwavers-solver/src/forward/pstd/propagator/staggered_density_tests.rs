//! Every PSTD velocity path divides each component by the density on that
//! component's own staggered grid (#1566).
//!
//! k-Wave (`kspaceFirstOrder3D`; Treeby & Cox 2010, J. Biomed. Opt. 15(2)
//! 021314, Eq. 8) updates `u_x ← u_x − Δt/rho0_sgx · ∂p/∂x`, with `rho0_sgx`
//! the density interpolated to `x + Δx/2`, and likewise for `y` and `z`. The
//! axisymmetric solver stores the radial velocity on the grid's `z` axis, so
//! it uses the `z` faces (`r + Δr/2`).
//!
//! From rest, one update gives `u_α = −Δt·P_α·∂p/∂α / ρ_α`, where neither the
//! PML factor `P_α` nor the gradient depends on the density. So `u_α·ρ_α` of a
//! heterogeneous run must equal `u_α·ρ₀` of a uniform run for the same
//! pressure, for every component on every path. A component that read another
//! axis's faces, or the node density, breaks that identity.

use crate::forward::pstd::config::{BoundaryConfig, PSTDConfig};
use crate::forward::pstd::implementation::core::orchestrator::PSTDSolver;
use crate::geometry::SolverGeometry;
use kwavers_boundary::CPMLConfig;
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::GridSource;
use leto::Array3;

const DX: f64 = 1e-3;
const C0: f64 = 1500.0;
const RHO0: f64 = 1000.0;

fn dt() -> f64 {
    0.3 * DX / C0
}

/// Varies along every axis with a different face offset per axis
/// (`+15.5` along x, `+3.5` along y, `+6k+3` along z), so no axis's faces
/// equal another's or the nodes.
fn layered_density(shape: [usize; 3]) -> Array3<f64> {
    Array3::from_shape_fn(shape, |[i, j, k]| {
        (3.0 * (k * k) as f64) + 31.0f64.mul_add(i as f64, 7.0f64.mul_add(j as f64, RHO0))
    })
}

/// The linear interpolant `½(ρ[i] + ρ[i+1])` along `axis`, with the last face
/// keeping the node value, written out independently of `MaterialFields`.
fn expected_face(rho: &Array3<f64>, axis: usize) -> Array3<f64> {
    let shape = rho.shape();
    Array3::from_shape_fn(shape, |index| {
        let mut next = index;
        next[axis] = (index[axis] + 1).min(shape[axis] - 1);
        0.5 * (rho[index] + rho[next])
    })
}

fn pressure(shape: [usize; 3]) -> Array3<f64> {
    Array3::from_shape_fn(shape, |[i, j, k]| {
        let phase = 0.4f64.mul_add(j as f64, 0.9f64.mul_add(i as f64, 0.7 * k as f64));
        1e5 * phase.sin() + 3e4 * (0.5 * k as f64).cos()
    })
}

/// One velocity update from rest; returns `[u_x, u_y, u_z]` and whether the
/// fused (precomputed-PML) path ran.
fn update_from_rest(
    density: &Array3<f64>,
    geometry: SolverGeometry,
    boundary: BoundaryConfig,
) -> ([Array3<f64>; 3], bool) {
    let [nx, ny, nz] = density.shape();
    let grid = Grid::new(nx, ny, nz, DX, DX, DX).expect("grid");
    let background = HomogeneousMedium::new(RHO0, C0, 0.0, 0.0, &grid);
    let mut medium = HeterogeneousMedium::from_homogeneous(&background, &grid).expect("medium");
    medium.density = density.clone();
    let config = PSTDConfig {
        dt: dt(),
        nt: 1,
        boundary,
        geometry,
        ..PSTDConfig::default()
    };
    let mut solver =
        PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).expect("solver");
    solver.fields.p = pressure([nx, ny, nz]);
    solver.update_velocity(dt()).expect("velocity update");
    let fused = solver.pml_exp.is_some();
    let fields = &solver.fields;
    (
        [fields.ux.clone(), fields.uy.clone(), fields.uz.clone()],
        fused,
    )
}

fn assert_each_component_uses_its_faces(
    shape: [usize; 3],
    geometry: SolverGeometry,
    boundary: fn() -> BoundaryConfig,
    axes: &[usize],
    expect_fused: bool,
) {
    let density = layered_density(shape);
    let uniform = Array3::from_elem(shape, RHO0);
    let (layered, fused) = update_from_rest(&density, geometry, boundary());
    let (reference, _) = update_from_rest(&uniform, geometry, boundary());
    assert_eq!(fused, expect_fused, "the test must run the intended path");
    for &axis in axes {
        let face = expected_face(&density, axis);
        let scale = reference[axis]
            .iter()
            .fold(0.0f64, |acc, &u| acc.max((u * RHO0).abs()));
        assert!(scale > 0.0, "axis {axis}: the pressure must drive u");
        let worst = layered[axis]
            .iter()
            .zip(face.iter())
            .zip(reference[axis].iter())
            .map(|((&u, &rho), &u_ref)| (u * rho - u_ref * RHO0).abs())
            .fold(0.0f64, f64::max);
        assert!(
            worst <= 1e-12 * scale,
            "{geometry:?} axis {axis}: u·ρ_face differs from the uniform run by {:.3e} (scale {scale:.3e})",
            worst
        );
    }
}

fn no_boundary() -> BoundaryConfig {
    BoundaryConfig::None
}

fn thin_cpml() -> BoundaryConfig {
    BoundaryConfig::CPML(CPMLConfig::with_thickness(3))
}

#[test]
fn unfused_cartesian_velocity_divides_each_component_by_its_faces() {
    assert_each_component_uses_its_faces(
        [12, 10, 8],
        SolverGeometry::Cartesian3D,
        no_boundary,
        &[0, 1, 2],
        false,
    );
}

#[test]
fn fused_cartesian_velocity_divides_each_component_by_its_faces() {
    assert_each_component_uses_its_faces(
        [12, 10, 8],
        SolverGeometry::Cartesian3D,
        thin_cpml,
        &[0, 1, 2],
        true,
    );
}

/// Axial `u_x` uses the x faces and radial `u_r` (grid z) the z faces.
#[test]
fn unfused_axisymmetric_velocity_divides_axial_and_radial_by_their_faces() {
    assert_each_component_uses_its_faces(
        [16, 1, 12],
        SolverGeometry::CylindricalAS,
        no_boundary,
        &[0, 2],
        false,
    );
}

#[test]
fn fused_axisymmetric_velocity_divides_axial_and_radial_by_their_faces() {
    assert_each_component_uses_its_faces(
        [16, 1, 12],
        SolverGeometry::CylindricalAS,
        thin_cpml,
        &[0, 2],
        true,
    );
}
