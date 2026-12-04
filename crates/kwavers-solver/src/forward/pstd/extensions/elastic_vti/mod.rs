//! VTI elastic PSTD extension.
//!
//! Implements a vertically transversely isotropic stress-velocity update with
//! constant stiffness coefficients and pointwise density, advanced via
//! pseudospectral derivatives.

use std::sync::Arc;

use crate::forward::nonlinear::kzk::spectral_helpers::wavenumber_vec;
use leto::Array3;

use kwavers_grid::Grid;
use kwavers_math::fft::{get_fft_for_grid, Complex64, Fft3d};

mod plugin;
mod spectral;

pub use plugin::VtiElasticPlugin;
use spectral::{spectral_derivative, SpectralAxis};

#[derive(Debug, Clone)]
pub struct VtiConfig {
    pub c11: f64,
    pub c13: f64,
    pub c33: f64,
    pub c44: f64,
    pub c66: f64,
    pub density: Array3<f64>,
}

#[derive(Debug)]
pub struct VtiElasticSolver {
    config: VtiConfig,
    pub vx: Array3<f64>,
    pub vy: Array3<f64>,
    pub vz: Array3<f64>,
    pub sxx: Array3<f64>,
    pub syy: Array3<f64>,
    pub szz: Array3<f64>,
    pub sxz: Array3<f64>,
    pub sxy: Array3<f64>,
    pub syz: Array3<f64>,
    fft: Arc<Fft3d>,
    kx: Vec<f64>,
    ky: Vec<f64>,
    kz: Vec<f64>,
    spectral_field: Array3<Complex64>,
    spectral_scratch: Array3<Complex64>,
    dvx_dx: Array3<f64>,
    dvy_dy: Array3<f64>,
    dvz_dz: Array3<f64>,
    dvx_dz: Array3<f64>,
    dvz_dx: Array3<f64>,
    dvx_dy: Array3<f64>,
    dvy_dx: Array3<f64>,
    dvy_dz: Array3<f64>,
    dvz_dy: Array3<f64>,
    dsxx_dx: Array3<f64>,
    dsyy_dy: Array3<f64>,
    dszz_dz: Array3<f64>,
    dsxz_dx: Array3<f64>,
    dsxz_dz: Array3<f64>,
    dsxy_dx: Array3<f64>,
    dsxy_dy: Array3<f64>,
    dsyz_dy: Array3<f64>,
    dsyz_dz: Array3<f64>,
}

impl VtiElasticSolver {
    #[must_use]
    pub fn new(grid: &Grid, config: VtiConfig) -> Self {
        let shape = (grid.nx, grid.ny, grid.nz);
        Self {
            config,
            vx: Array3::zeros(shape),
            vy: Array3::zeros(shape),
            vz: Array3::zeros(shape),
            sxx: Array3::zeros(shape),
            syy: Array3::zeros(shape),
            szz: Array3::zeros(shape),
            sxz: Array3::zeros(shape),
            sxy: Array3::zeros(shape),
            syz: Array3::zeros(shape),
            fft: get_fft_for_grid(grid.nx, grid.ny, grid.nz),
            kx: wavenumber_vec(grid.nx, grid.dx),
            ky: wavenumber_vec(grid.ny, grid.dy),
            kz: wavenumber_vec(grid.nz, grid.dz),
            spectral_field: Array3::zeros(shape),
            spectral_scratch: Array3::zeros(shape),
            dvx_dx: Array3::zeros(shape),
            dvy_dy: Array3::zeros(shape),
            dvz_dz: Array3::zeros(shape),
            dvx_dz: Array3::zeros(shape),
            dvz_dx: Array3::zeros(shape),
            dvx_dy: Array3::zeros(shape),
            dvy_dx: Array3::zeros(shape),
            dvy_dz: Array3::zeros(shape),
            dvz_dy: Array3::zeros(shape),
            dsxx_dx: Array3::zeros(shape),
            dsyy_dy: Array3::zeros(shape),
            dszz_dz: Array3::zeros(shape),
            dsxz_dx: Array3::zeros(shape),
            dsxz_dz: Array3::zeros(shape),
            dsxy_dx: Array3::zeros(shape),
            dsxy_dy: Array3::zeros(shape),
            dsyz_dy: Array3::zeros(shape),
            dsyz_dz: Array3::zeros(shape),
        }
    }

    pub fn step(&mut self, dt: f64, grid: &Grid) {
        spectral_derivative(
            self.fft.as_ref(),
            &self.vx,
            &self.kx,
            SpectralAxis::X,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dvx_dx,
        );
        if grid.ny > 1 {
            spectral_derivative(
                self.fft.as_ref(),
                &self.vy,
                &self.ky,
                SpectralAxis::Y,
                &mut self.spectral_field,
                &mut self.spectral_scratch,
                &mut self.dvy_dy,
            );
        } else {
            self.dvy_dy.fill(0.0);
        }
        spectral_derivative(
            self.fft.as_ref(),
            &self.vz,
            &self.kz,
            SpectralAxis::Z,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dvz_dz,
        );
        spectral_derivative(
            self.fft.as_ref(),
            &self.vx,
            &self.kz,
            SpectralAxis::Z,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dvx_dz,
        );
        spectral_derivative(
            self.fft.as_ref(),
            &self.vz,
            &self.kx,
            SpectralAxis::X,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dvz_dx,
        );
        spectral_derivative(
            self.fft.as_ref(),
            &self.vy,
            &self.kx,
            SpectralAxis::X,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dvy_dx,
        );
        spectral_derivative(
            self.fft.as_ref(),
            &self.vy,
            &self.kz,
            SpectralAxis::Z,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dvy_dz,
        );
        if grid.ny > 1 {
            spectral_derivative(
                self.fft.as_ref(),
                &self.vx,
                &self.ky,
                SpectralAxis::Y,
                &mut self.spectral_field,
                &mut self.spectral_scratch,
                &mut self.dvx_dy,
            );
            spectral_derivative(
                self.fft.as_ref(),
                &self.vz,
                &self.ky,
                SpectralAxis::Y,
                &mut self.spectral_field,
                &mut self.spectral_scratch,
                &mut self.dvz_dy,
            );
        } else {
            self.dvx_dy.fill(0.0);
            self.dvz_dy.fill(0.0);
        }

        let c12 = self.config.c11 - 2.0 * self.config.c66;
        for (
            ((((((((sxx, syy), szz), sxz), sxy), syz), &dvx_dx), &dvy_dy), &dvz_dz),
            (((&dvx_dz, &dvz_dx), (&dvx_dy, &dvy_dx)), (&dvy_dz, &dvz_dy)),
        ) in self
            .sxx
            .iter_mut()
            .zip(self.syy.iter_mut())
            .zip(self.szz.iter_mut())
            .zip(self.sxz.iter_mut())
            .zip(self.sxy.iter_mut())
            .zip(self.syz.iter_mut())
            .zip(self.dvx_dx.iter())
            .zip(self.dvy_dy.iter())
            .zip(self.dvz_dz.iter())
            .zip(
                self.dvx_dz
                    .iter()
                    .zip(self.dvz_dx.iter())
                    .zip(self.dvx_dy.iter().zip(self.dvy_dx.iter()))
                    .zip(self.dvy_dz.iter().zip(self.dvz_dy.iter())),
            )
        {
            *sxx += dt * (self.config.c11 * dvx_dx + c12 * dvy_dy + self.config.c13 * dvz_dz);
            *syy += dt * (c12 * dvx_dx + self.config.c11 * dvy_dy + self.config.c13 * dvz_dz);
            *szz += dt * (self.config.c13 * (dvx_dx + dvy_dy) + self.config.c33 * dvz_dz);
            *sxz += dt * self.config.c44 * (dvx_dz + dvz_dx);
            *sxy += dt * self.config.c66 * (dvx_dy + dvy_dx);
            *syz += dt * self.config.c44 * (dvy_dz + dvz_dy);
        }

        spectral_derivative(
            self.fft.as_ref(),
            &self.sxx,
            &self.kx,
            SpectralAxis::X,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dsxx_dx,
        );
        if grid.ny > 1 {
            spectral_derivative(
                self.fft.as_ref(),
                &self.syy,
                &self.ky,
                SpectralAxis::Y,
                &mut self.spectral_field,
                &mut self.spectral_scratch,
                &mut self.dsyy_dy,
            );
        } else {
            self.dsyy_dy.fill(0.0);
        }
        spectral_derivative(
            self.fft.as_ref(),
            &self.szz,
            &self.kz,
            SpectralAxis::Z,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dszz_dz,
        );
        spectral_derivative(
            self.fft.as_ref(),
            &self.sxz,
            &self.kx,
            SpectralAxis::X,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dsxz_dx,
        );
        spectral_derivative(
            self.fft.as_ref(),
            &self.sxz,
            &self.kz,
            SpectralAxis::Z,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dsxz_dz,
        );
        spectral_derivative(
            self.fft.as_ref(),
            &self.sxy,
            &self.kx,
            SpectralAxis::X,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dsxy_dx,
        );
        spectral_derivative(
            self.fft.as_ref(),
            &self.syz,
            &self.kz,
            SpectralAxis::Z,
            &mut self.spectral_field,
            &mut self.spectral_scratch,
            &mut self.dsyz_dz,
        );
        if grid.ny > 1 {
            spectral_derivative(
                self.fft.as_ref(),
                &self.sxy,
                &self.ky,
                SpectralAxis::Y,
                &mut self.spectral_field,
                &mut self.spectral_scratch,
                &mut self.dsxy_dy,
            );
            spectral_derivative(
                self.fft.as_ref(),
                &self.syz,
                &self.ky,
                SpectralAxis::Y,
                &mut self.spectral_field,
                &mut self.spectral_scratch,
                &mut self.dsyz_dy,
            );
        } else {
            self.dsxy_dy.fill(0.0);
            self.dsyz_dy.fill(0.0);
        }

        for (
            ((((((vx, vy), vz), &rho), &dsxx_dx), &dsyy_dy), &dszz_dz),
            (((&dsxz_dx, &dsxz_dz), (&dsxy_dx, &dsxy_dy)), (&dsyz_dy, &dsyz_dz)),
        ) in self
            .vx
            .iter_mut()
            .zip(self.vy.iter_mut())
            .zip(self.vz.iter_mut())
            .zip(self.config.density.iter())
            .zip(self.dsxx_dx.iter())
            .zip(self.dsyy_dy.iter())
            .zip(self.dszz_dz.iter())
            .zip(
                self.dsxz_dx
                    .iter()
                    .zip(self.dsxz_dz.iter())
                    .zip(self.dsxy_dx.iter().zip(self.dsxy_dy.iter()))
                    .zip(self.dsyz_dy.iter().zip(self.dsyz_dz.iter())),
            )
        {
            if rho <= 0.0 {
                continue;
            }
            let inv_rho = dt / rho;
            *vx += inv_rho * (dsxx_dx + dsxy_dy + dsxz_dz);
            *vy += inv_rho * (dsxy_dx + dsyy_dy + dsyz_dz);
            *vz += inv_rho * (dsxz_dx + dsyz_dy + dszz_dz);
        }
    }

    #[must_use]
    pub fn pressure_field(&self) -> Array3<f64> {
        let mut pressure = Array3::zeros(self.sxx.shape());
        for (((p, &sxx), &syy), &szz) in pressure
            .iter_mut()
            .zip(self.sxx.iter())
            .zip(self.syy.iter())
            .zip(self.szz.iter())
        {
            *p = -(sxx + syy + szz) / 3.0;
        }
        pressure
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh_modes_use_the_xy_and_yz_shear_stiffness_on_2d_and_3d_grids() {
        let k = std::f64::consts::TAU / 16.0;
        let dt = 0.05;
        let (c44, c66, density) = (3.0, 5.0, 2.0);
        for ny in [1, 4] {
            let grid = Grid::new(16, ny, 16, 1.0, 1.0, 1.0).unwrap();
            let config = VtiConfig {
                c11: 12.0,
                c13: 4.0,
                c33: 10.0,
                c44,
                c66,
                density: Array3::from_elem([16, ny, 16], density),
            };
            let mut solver = VtiElasticSolver::new(&grid, config);
            solver.vy = Array3::from_shape_fn([16, ny, 16], |[x, _, z]| {
                (k * x as f64).sin() + (k * z as f64).sin()
            });

            solver.step(dt, &grid);

            assert!((solver.sxy[[0, 0, 0]] - dt * c66 * k).abs() < 1.0e-12);
            assert!((solver.syz[[0, 0, 0]] - dt * c44 * k).abs() < 1.0e-12);
            let expected_x_mode = 1.0 - dt * dt * c66 * k * k / density;
            let expected_z_mode = 1.0 - dt * dt * c44 * k * k / density;
            assert!((solver.vy[[4, 0, 0]] - expected_x_mode).abs() < 1.0e-12);
            assert!((solver.vy[[0, 0, 4]] - expected_z_mode).abs() < 1.0e-12);
        }
    }
}
