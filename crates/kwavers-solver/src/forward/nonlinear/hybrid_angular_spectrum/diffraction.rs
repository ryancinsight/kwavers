//! Diffraction operator using angular spectrum method
//!
//! Reference: Goodman (2005) "Introduction to Fourier Optics"

use super::HASConfig;
use apollo::{fft_2d_complex, ifft_2d_complex, Complex64};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::Array2 as LetoArray2;
use leto::Array3;
use std::f64::consts::PI;

/// Diffraction operator using FFT-based angular spectrum
pub struct HybridAsDiffractionOperator {
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    k: f64,
}

impl std::fmt::Debug for HybridAsDiffractionOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridAsDiffractionOperator")
            .field("nx", &self.nx)
            .field("ny", &self.ny)
            .field("dx", &self.dx)
            .field("dy", &self.dy)
            .field("k", &self.k)
            .finish()
    }
}

impl HybridAsDiffractionOperator {
    /// Create new diffraction operator
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(grid: &Grid, config: &HASConfig) -> KwaversResult<Self> {
        let k = TWO_PI * config.reference_frequency / config.sound_speed;

        Ok(Self {
            nx: grid.nx,
            ny: grid.ny,
            dx: grid.dx,
            dy: grid.dy,
            k,
        })
    }

    /// Apply diffraction step
    ///
    /// Propagates field by distance dz using angular spectrum
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn apply(&self, pressure: &Array3<f64>, dz: f64) -> KwaversResult<Array3<f64>> {
        let nz = pressure.shape()[2];
        let mut result = pressure.clone();

        // Process each z-plane
        for k_plane in 0..nz {
            // Extract 2D slice
            let mut plane = Array3::zeros((self.nx, self.ny, 1));
            for i in 0..self.nx {
                for j in 0..self.ny {
                    plane[[i, j, 0]] = pressure[[i, j, k_plane]];
                }
            }

            // Apply angular spectrum
            let propagated = self.propagate_2d_plane(&plane, dz)?;

            // Copy back
            for i in 0..self.nx {
                for j in 0..self.ny {
                    result[[i, j, k_plane]] = propagated[[i, j, 0]];
                }
            }
        }

        Ok(result)
    }

    /// Propagate a complex 2D phasor plane by distance `dz` using the exact
    /// angular-spectrum propagator `exp(i * k_z * dz)` for propagating modes
    /// and `exp(-|k_z| * |dz|)` for evanescent modes.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    pub fn apply_complex(
        &self,
        pressure: &Array3<Complex64>,
        dz: f64,
    ) -> KwaversResult<Array3<Complex64>> {
        let nz = pressure.shape()[2];
        let mut result = Array3::from_elem((self.nx, self.ny, nz), Complex64::new(0.0, 0.0));
        for k_plane in 0..nz {
            let mut data = Vec::with_capacity(self.nx * self.ny);
            for i in 0..self.nx {
                for j in 0..self.ny {
                    data.push(pressure[[i, j, k_plane]]);
                }
            }
            let propagated = self.propagate_2d_plane_complex(data, dz);
            for i in 0..self.nx {
                for j in 0..self.ny {
                    result[[i, j, k_plane]] = propagated[[i, j]];
                }
            }
        }
        Ok(result)
    }

    fn propagate_2d_plane_complex(&self, data: Vec<Complex64>, dz: f64) -> LetoArray2<Complex64> {
        let field = LetoArray2::from_shape_vec([self.nx, self.ny], data)
            .expect("hybrid angular-spectrum plane shape must match its Leto FFT shape");
        let mut spectrum = fft_2d_complex(&field);

        let kx_max = PI / self.dx;
        let ky_max = PI / self.dy;
        let dkx = TWO_PI / (self.nx as f64 * self.dx);
        let dky = TWO_PI / (self.ny as f64 * self.dy);
        let k_sq = self.k * self.k;
        let abs_dz = dz.abs();
        let half_nx = self.nx / 2;
        let half_ny = self.ny / 2;

        for i in 0..self.nx {
            let kx = if i < half_nx {
                dkx * i as f64
            } else {
                dkx * (i as f64 - self.nx as f64)
            };
            if kx.abs() > kx_max {
                continue;
            }
            let kx_sq = kx * kx;
            for j in 0..self.ny {
                let ky = if j < half_ny {
                    dky * j as f64
                } else {
                    dky * (j as f64 - self.ny as f64)
                };
                if ky.abs() <= ky_max {
                    let kz_sq = k_sq - kx_sq - ky * ky;
                    if kz_sq >= 0.0 {
                        let kz = kz_sq.sqrt();
                        spectrum[[i, j]] *= Complex64::from_polar(1.0, kz * dz);
                    } else {
                        let kz = (-kz_sq).sqrt();
                        spectrum[[i, j]] *= (-kz * abs_dz).exp();
                    }
                }
            }
        }

        ifft_2d_complex(&spectrum)
    }

    fn propagate_2d_plane(&self, plane: &Array3<f64>, dz: f64) -> KwaversResult<Array3<f64>> {
        let mut data = Vec::with_capacity(self.nx * self.ny);
        for i in 0..self.nx {
            for j in 0..self.ny {
                data.push(Complex64::new(plane[[i, j, 0]], 0.0));
            }
        }
        let propagated = self.propagate_2d_plane_complex(data, dz);

        let mut result = Array3::zeros((self.nx, self.ny, 1));
        for i in 0..self.nx {
            for j in 0..self.ny {
                result[[i, j, 0]] = propagated[[i, j]].re;
            }
        }

        Ok(result)
    }
}
