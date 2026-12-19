//! Axis-major inverse velocity-face density upload layout.

use kwavers_medium::material_fields::staggered_face_density;

/// A uniform field retains one inverse-density array. A heterogeneous
/// field packs three contiguous arrays [x | y | z], each in grid C order.
/// The shader distinguishes the layouts by the runtime array length.
pub(super) fn pack_inverse_face_density(shape: [usize; 3], rho: &[f32], packed: &mut Vec<f32>) {
    let [nx, ny, nz] = shape;
    let total = nx * ny * nz;
    assert_eq!(rho.len(), total, "density must span the PSTD grid");
    assert!(rho.iter().all(|r| r.is_finite() && *r > 0.0));
    let uniform = rho.iter().all(|r| *r == rho[0]);
    let len = if uniform { total } else { 3 * total };
    if packed.len() != len {
        // Drop the larger host allocation when a scan switches back to uniform.
        *packed = vec![0.0; len];
    }
    if uniform {
        packed.fill(1.0 / rho[0]);
        return;
    }
    for axis in 0..3 {
        let mut out = packed[axis * total..][..total].iter_mut();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let face = staggered_face_density(shape, [i, j, k], axis, |[x, y, z]| {
                        f64::from(rho[(x * ny + y) * nz + z])
                    });
                    *out.next().expect("one face per grid point") = (1.0 / face) as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_layout_distinguishes_axes_terminal_faces_and_uniform_transitions() {
        let shape = [3, 2, 1];
        let rho = [1000.0, 1200.0, 1400.0, 1600.0, 1800.0, 2000.0];
        let mut packed = Vec::new();
        pack_inverse_face_density(shape, &[1000.0; 6], &mut packed);
        assert_eq!(packed, vec![1.0_f32 / 1000.0; 6]);
        pack_inverse_face_density(shape, &rho, &mut packed);
        let expected = [
            1200.0, 1400.0, 1600.0, 1800.0, 1800.0, 2000.0, 1100.0, 1200.0, 1500.0, 1600.0, 1900.0,
            2000.0, 1000.0, 1200.0, 1400.0, 1600.0, 1800.0, 2000.0,
        ];
        for (actual, face) in packed.iter().zip(expected) {
            assert_eq!(*actual, 1.0_f32 / face);
        }
        assert_eq!(packed.len(), 18);
        let pointer = packed.as_ptr();
        pack_inverse_face_density(shape, &rho, &mut packed);
        assert_eq!(
            pointer,
            packed.as_ptr(),
            "same layout reuses the allocation"
        );
        pack_inverse_face_density(shape, &[1250.0; 6], &mut packed);
        assert_eq!(packed, vec![1.0_f32 / 1250.0; 6]);
    }
}
