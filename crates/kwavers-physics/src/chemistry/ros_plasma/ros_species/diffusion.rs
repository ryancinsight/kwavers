//! Conservative, cell-centred diffusion with impermeable (zero-flux) faces.

use super::concentrations::ROSConcentrations;
use leto::Array3;

impl ROSConcentrations {
    /// Diffuse all species with zero normal flux at the domain boundary.
    /// Forward Euler is used under the anisotropic positivity bound;
    /// otherwise use three successive conservative backward-Euler line solves.
    /// The latter is first-order accurate in time, not Crank–Nicolson.
    ///
    /// # Panics
    /// Panics for nonfinite or negative time, nonpositive spacing, or an
    /// unrepresentable diffusion Courant number.
    pub fn apply_diffusion(&mut self, dx: f64, dy: f64, dz: f64, dt: f64) {
        assert!(dt.is_finite() && dt >= 0.0);
        assert!([dx, dy, dz].iter().all(|h| h.is_finite() && *h > 0.0));
        let shape = [self.shape.0, self.shape.1, self.shape.2];
        if dt == 0.0 || shape.contains(&0) {
            return;
        }
        let spacing = [dx, dy, dz];
        let longest = *shape.iter().max().unwrap_or(&0);
        let mut diagonal = vec![0.0; longest];
        let mut ratio = vec![0.0; longest];
        let mut rhs = vec![0.0; longest];
        for (species, field) in &mut self.fields {
            let d = species.diffusion_coefficient();
            let alpha = std::array::from_fn::<_, 3, _>(|axis| {
                if shape[axis] > 1 {
                    (d * dt / spacing[axis]) / spacing[axis]
                } else {
                    0.0
                }
            });
            assert!(alpha.iter().all(|a| a.is_finite() && *a >= 0.0));
            if alpha.iter().sum::<f64>() <= 0.5 {
                let mut next = field.clone();
                for i in 0..shape[0] {
                    for j in 0..shape[1] {
                        for k in 0..shape[2] {
                            let index = [i, j, k];
                            let center = field[index];
                            let mut outgoing: f64 = 0.0;
                            let mut incoming = 0.0;
                            for axis in 0..3 {
                                let mut degree = 0.0;
                                if index[axis] > 0 {
                                    let mut neighbor = index;
                                    neighbor[axis] -= 1;
                                    degree += 1.0;
                                    incoming += alpha[axis] * field[neighbor];
                                }
                                if index[axis] + 1 < shape[axis] {
                                    let mut neighbor = index;
                                    neighbor[axis] += 1;
                                    degree += 1.0;
                                    incoming += alpha[axis] * field[neighbor];
                                }
                                outgoing += degree * alpha[axis];
                            }
                            next[index] = (1.0 - outgoing).mul_add(center, incoming);
                        }
                    }
                }
                *field = next;
            } else {
                for (axis, &a) in alpha.iter().enumerate() {
                    if a > 0.0 {
                        backward_axis(field, shape, axis, a, &mut diagonal, &mut ratio, &mut rhs);
                    }
                }
            }
        }
    }
}

/// Solve (I - alpha L) along every line. At a reflecting face the
/// diagonal is 1+alpha rather than 1+2alpha. Each matrix is symmetric,
/// strictly diagonally dominant and conserves the line sum.
fn backward_axis(
    field: &mut Array3<f64>,
    shape: [usize; 3],
    axis: usize,
    alpha: f64,
    diagonal: &mut [f64],
    ratio: &mut [f64],
    rhs: &mut [f64],
) {
    let n = shape[axis];
    let b = (axis + 1) % 3;
    let c = (axis + 2) % 3;
    // Write each interior pivot as alpha + q, rather than subtracting
    // nearly equal O(alpha) terms. q advances by a positive recurrence,
    // including the reflecting last row. This preserves the uniform mode
    // even when alpha is much larger than 1/epsilon.
    let mut q: f64 = 1.0;
    for i in 0..n {
        let last = i + 1 == n;
        // Compute alpha/(alpha+q) without overflowing alpha+q.
        let fraction = if alpha >= q {
            1.0 / (1.0 + q / alpha)
        } else {
            let scaled = alpha / q;
            scaled / (1.0 + scaled)
        };
        if last {
            diagonal[i] = 1.0 / q;
            ratio[i] = alpha / q;
        } else {
            diagonal[i] = if alpha >= q {
                (1.0 / alpha) * fraction
            } else {
                (1.0 / q) * (1.0 - fraction)
            };
            ratio[i] = fraction;
            q = fraction.mul_add(q, 1.0);
        }
    }
    for j in 0..shape[b] {
        for k in 0..shape[c] {
            let mut index = [0; 3];
            index[b] = j;
            index[c] = k;
            rhs[0] = field[index] * diagonal[0];
            for i in 1..n {
                index[axis] = i;
                rhs[i] = ratio[i].mul_add(rhs[i - 1], field[index] * diagonal[i]);
            }
            for i in (0..n - 1).rev() {
                rhs[i] = ratio[i].mul_add(rhs[i + 1], rhs[i]);
            }
            for (i, &value) in rhs[..n].iter().enumerate() {
                index[axis] = i;
                field[index] = value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chemistry::ros_plasma::ros_species::ROSSpecies;

    #[test]
    fn uniform_field_survives_both_diffusion_paths() {
        for dt in [1e-6, 1e-3] {
            let mut ros = ROSConcentrations::new(5, 4, 3);
            let species = ROSSpecies::AtomicHydrogen;
            ros.get_mut(species).unwrap().fill(1.0);
            ros.apply_diffusion(1e-6, 2e-6, 3e-6, dt);
            assert!(ros
                .get(species)
                .unwrap()
                .iter()
                .all(|c| (*c - 1.0).abs() < 1e-12));
        }
    }

    #[test]
    fn impulse_conserves_mass_and_spreads_along_every_axis() {
        for dt in [1e-6, 1e-3] {
            let mut ros = ROSConcentrations::new(5, 5, 5);
            let species = ROSSpecies::AtomicHydrogen;
            ros.get_mut(species).unwrap()[[2, 2, 2]] = 1.0;
            ros.apply_diffusion(1e-6, 2e-6, 3e-6, dt);
            let field = ros.get(species).unwrap();
            assert!((field.iter().copied().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(field.iter().all(|c| *c >= 0.0));
            for index in [[1, 2, 2], [2, 1, 2], [2, 2, 1]] {
                assert!(field[index] > 0.0);
            }
        }
    }

    #[test]
    fn extreme_courant_number_approaches_uniform_mass_conservatively() {
        let mut ros = ROSConcentrations::new(7, 1, 1);
        let species = ROSSpecies::AtomicHydrogen;
        ros.get_mut(species).unwrap()[[3, 0, 0]] = 1.0;
        ros.apply_diffusion(1e-6, 1e-6, 1e-6, 1e15);
        let field = ros.get(species).unwrap();
        for &value in field.iter() {
            assert!((value - 1.0 / 7.0).abs() < 1e-12);
        }
    }

    #[test]
    fn reflecting_line_eigenmode_matches_backward_euler() {
        let species = ROSSpecies::AtomicHydrogen;
        let dt = 1e-3;
        let h = 1e-6;
        let alpha = species.diffusion_coefficient() * dt / (h * h);
        let n = 7;
        let theta = std::f64::consts::PI / n as f64;
        let gain = 1.0 / (1.0 + 2.0 * alpha * (1.0 - theta.cos()));
        for axis in 0..3 {
            let mut shape = [1; 3];
            shape[axis] = n;
            let mut ros = ROSConcentrations::new(shape[0], shape[1], shape[2]);
            for i in 0..n {
                let mut index = [0; 3];
                index[axis] = i;
                ros.get_mut(species).unwrap()[index] = 1.0 + 0.5 * (theta * (i as f64 + 0.5)).cos();
            }
            ros.apply_diffusion(h, h, h, dt);
            for i in 0..n {
                let mut index = [0; 3];
                index[axis] = i;
                let expected = 1.0 + 0.5 * gain * (theta * (i as f64 + 0.5)).cos();
                assert!((ros.get(species).unwrap()[index] - expected).abs() < 1e-12);
            }
        }
    }
}
