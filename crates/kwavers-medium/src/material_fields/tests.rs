//! Verification that sampling reproduces the medium's own property values.

use super::*;
use crate::homogeneous::HomogeneousMedium;

fn grid() -> Grid {
    Grid::new(4, 3, 2, 1.0e-4, 1.0e-4, 1.0e-4).expect("valid grid")
}

/// Every sampled field equals what the medium reports at that cell — the whole
/// contract of this type. A field that silently kept its zero initialization
/// (the failure mode when a property is added to the struct but not to the
/// sampling loop) is exactly what this catches.
#[test]
fn sampling_reproduces_medium_properties() {
    let grid = grid();
    let medium = HomogeneousMedium::water(&grid);
    let fields = MaterialFields::sample(&medium, &grid);

    let shape = [grid.nx, grid.ny, grid.nz];
    for field in [
        &fields.rho0,
        &fields.c0,
        &fields.alpha0,
        &fields.alpha_power,
        &fields.nonlinearity,
    ] {
        assert_eq!(field.shape(), shape);
    }

    for k in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                let (x, y, z) = grid.indices_to_coordinates(i, j, k);
                let index = [i, j, k];
                assert_eq!(fields.rho0[index], medium.density(i, j, k).into_base());
                assert_eq!(fields.c0[index], medium.sound_speed(i, j, k).into_base());
                assert_eq!(
                    fields.alpha0[index],
                    medium.alpha_coefficient(x, y, z, &grid).into_base()
                );
                assert_eq!(
                    fields.alpha_power[index],
                    medium.alpha_power(x, y, z, &grid)
                );
                assert_eq!(
                    fields.nonlinearity[index],
                    medium.nonlinearity(i, j, k).into_base()
                );
            }
        }
    }

    // Water is a real medium: positive density, speed and exponent.
    assert!(fields.rho0[[0, 0, 0]] > 0.0);
    assert!(fields.c0[[0, 0, 0]] > 0.0);
    assert!(fields.alpha_power[[0, 0, 0]] > 0.0);
}

#[test]
fn bulk_modulus_is_rho_c_squared() {
    let grid = grid();
    let medium = HomogeneousMedium::water(&grid);
    let fields = MaterialFields::sample(&medium, &grid);
    let modulus = fields.bulk_modulus();

    assert_eq!(modulus.shape(), fields.rho0.shape());
    for k in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                let index = [i, j, k];
                let expected = fields.rho0[index] * fields.c0[index] * fields.c0[index];
                assert_eq!(modulus[index], expected);
            }
        }
    }
}

#[test]
fn losslessness_tracks_the_absorption_prefactor() {
    let grid = grid();
    let mut fields = MaterialFields::new((grid.nx, grid.ny, grid.nz));
    assert!(fields.is_lossless(), "a zeroed field set is lossless");

    fields.alpha0[[2, 1, 0]] = 0.5;
    assert!(
        !fields.is_lossless(),
        "a single absorbing cell makes the medium lossy"
    );
}

/// k-Wave's `rho0_sgx = interpn(x, rho0, x + dx/2, '*linear')`, with the
/// out-of-range last face set back to `rho0`: every interior face is the mean
/// of its two nodes and the far face keeps its node value, independently per
/// axis. A density step between y = 1 and y = 2 therefore shows up only on the
/// y face at j = 1, which sits on the interface and takes the mean.
#[test]
fn staggered_density_is_the_k_wave_face_interpolant() {
    let mut fields = MaterialFields::new((4, 3, 2));
    for i in 0..4 {
        for j in 0..3 {
            for k in 0..2 {
                fields.rho0[[i, j, k]] = if j >= 2 { 1200.0 } else { 1000.0 };
            }
        }
    }
    fields.rho0[[1, 0, 0]] = 1100.0;
    assert!(!fields.has_uniform_density());

    let [x_face, y_face, z_face] = fields.staggered_density();
    assert_eq!(x_face[[0, 0, 0]], 1050.0, "x face between 1000 and 1100");
    assert_eq!(x_face[[1, 0, 0]], 1050.0, "x face between 1100 and 1000");
    assert_eq!(
        x_face[[3, 0, 0]],
        1000.0,
        "last x face keeps its node value"
    );
    assert_eq!(y_face[[0, 0, 0]], 1000.0, "y face inside the 1000 layer");
    assert_eq!(y_face[[0, 1, 1]], 1100.0, "y face on the density step");
    assert_eq!(
        y_face[[0, 2, 1]],
        1200.0,
        "last y face keeps its node value"
    );
    assert_eq!(z_face[[2, 2, 0]], 1200.0, "z face inside the 1200 layer");
    assert_eq!(z_face[[1, 0, 0]], 1050.0, "z face between 1100 and 1000");
    assert_eq!(
        z_face[[1, 0, 1]],
        1000.0,
        "last z face keeps its node value"
    );
}

/// On a uniform medium the faces are the nodes to the bit, which is what lets
/// a solver use the node density in place of storing three copies.
#[test]
fn uniform_density_faces_equal_the_nodes() {
    let grid = grid();
    let fields = MaterialFields::sample(&HomogeneousMedium::water(&grid), &grid);
    assert!(fields.has_uniform_density());
    for face in fields.staggered_density() {
        let same = face
            .iter()
            .zip(fields.rho0.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same);
    }
}

/// A NaN density used to be floored to 1 kg/m³ by the heterogeneous medium's
/// accessor and simulated as a 1 kg/m³ cell; it now reaches the sampled field
/// and the shared construction check refuses it (#1865).
#[test]
fn non_physical_density_or_speed_is_refused_not_floored() {
    use crate::heterogeneous::HeterogeneousMedium;
    let grid = Grid::new(4, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(4, 3, 2, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    medium.sound_speed[[2, 1, 1]] = 2500.0;
    assert_eq!(
        MaterialFields::sample(&medium, &grid)
            .reference_speed()
            .unwrap(),
        2500.0
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1000.0] {
        medium.density[[1, 1, 0]] = bad;
        let fields = MaterialFields::sample(&medium, &grid);
        assert_eq!(fields.rho0[[1, 1, 0]].to_bits(), bad.to_bits());
        let err = fields.reference_speed().unwrap_err();
        assert!(err.to_string().contains("density"), "{bad}: {err}");
    }
    medium.density[[1, 1, 0]] = 1000.0;
    medium.sound_speed[[0, 0, 0]] = f64::NAN;
    let err = MaterialFields::sample(&medium, &grid)
        .reference_speed()
        .unwrap_err();
    assert!(err.to_string().contains("sound_speed"), "{err}");
}

/// Finite positive values below the physical floor are still raised to it.
#[test]
fn finite_positive_density_keeps_its_floor() {
    use crate::core::MIN_PHYSICAL_DENSITY;
    use crate::heterogeneous::HeterogeneousMedium;
    let grid = Grid::new(2, 2, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(2, 2, 2, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(0.25 * MIN_PHYSICAL_DENSITY);
    let fields = MaterialFields::sample(&medium, &grid);
    assert!(fields.rho0.iter().all(|&rho| rho == MIN_PHYSICAL_DENSITY));
    assert!(fields.reference_speed().is_ok());
}

#[test]
fn compact_density_aliases_uniform_nodes_and_owns_heterogeneous_faces() {
    let mut fields = MaterialFields::new((3, 1, 2));
    fields.rho0.fill(1000.0);
    let uniform = StaggeredDensity::new(&fields);
    for axis in 0..3 {
        assert!(std::ptr::eq(
            uniform.face(&fields.rho0, axis),
            &raw const fields.rho0
        ));
    }

    fields.rho0[[1, 0, 1]] = 1800.0;
    let varied = StaggeredDensity::new(&fields);
    assert_eq!(varied.face(&fields.rho0, 0)[[0, 0, 1]], 1400.0);
    assert_eq!(varied.face(&fields.rho0, 1)[[1, 0, 1]], 1800.0);
    assert_eq!(varied.face(&fields.rho0, 2)[[1, 0, 0]], 1400.0);
    assert_eq!(varied.face(&fields.rho0, 2)[[1, 0, 1]], 1800.0);
}
