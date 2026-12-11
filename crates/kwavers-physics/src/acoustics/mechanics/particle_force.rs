//! Conservative acoustic radiation force on a small, lossless sphere.
//!
//! Gor'kov (1962): U = V[f1 <p²>/(2 rho c²) - 3 f2 rho <v²>/4].
//! This model is not the finite-ka scattering force and does not include
//! absorption, streaming, viscosity, or particle resonances.

use aequitas::systems::si::quantities::{
    Dimensionless, Energy, Force, Frequency, Length, MassDensity, Pressure, SpringStiffness,
    Velocity,
};
use eunomia::{Complex, RealField};
use kwavers_grid::Grid;
use leto::Array3;

/// Invalid inputs and unsupported physical or numerical domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayleighError {
    /// Nonfinite or nonphysical input.
    InvalidInput,
    /// The conservative Rayleigh policy limit ka <= 0.1 was exceeded.
    OutsideRayleighRegime,
    /// Field shape does not match grid geometry.
    Shape,
    /// A centered stencil crosses the sample domain.
    Boundary,
    /// A result was not representable.
    NonFinite,
}

type Result<T> = core::result::Result<T, RayleighError>;

fn positive<T: RealField>(x: T) -> bool {
    x.is_finite() && x > T::ZERO
}

/// Medium and particle-dependent, reusable conservative potential weights.
#[derive(Debug, Clone, Copy)]
pub struct RayleighSphere<T = f64> {
    pressure_weight: T,
    velocity_weight: T,
}

impl<T: RealField> RayleighSphere<T> {
    /// Construct for a homogeneous inviscid host and a nonresonant sphere.
    /// Ratios are particle/host. The size guard is necessary, not sufficient
    /// for validity near resonances or in thermoviscous regimes.
    ///
    /// # Errors
    /// Invalid material values, size parameter, or nonfinite coefficients.
    pub fn new(
        radius: Length<T>,
        frequency: Frequency<T>,
        density: MassDensity<T>,
        sound_speed: Velocity<T>,
        density_ratio: Dimensionless<T>,
        compressibility_ratio: Dimensionless<T>,
    ) -> Result<Self> {
        let a = radius.into_base();
        let f = frequency.into_base();
        let rho = density.into_base();
        let c = sound_speed.into_base();
        let d = density_ratio.into_base();
        let b = compressibility_ratio.into_base();
        if ![a, f, rho, c, d, b].into_iter().all(positive) {
            return Err(RayleighError::InvalidInput);
        }
        let ka = T::TAU * (a * (f / c));
        if !positive(ka) {
            return Err(RayleighError::NonFinite);
        }
        if ka > T::from_f64(0.1) {
            return Err(RayleighError::OutsideRayleighRegime);
        }
        let f1 = T::ONE - b;
        let half = T::from_f64(0.5);
        let two = T::from_f64(2.0);
        let f2 = if d >= T::ONE {
            (T::ONE - T::ONE / d) / (T::ONE + half / d)
        } else {
            two * (d - T::ONE) / (two * d + T::ONE)
        };
        let half_volume = T::TAU / T::from_f64(3.0) * a * a * a;
        let pressure_weight = half_volume * f1 / rho / c / c;
        let velocity_weight = -T::from_f64(1.5) * half_volume * f2 * rho;
        if !positive(half_volume) || !pressure_weight.is_finite() || !velocity_weight.is_finite() {
            return Err(RayleighError::NonFinite);
        }
        Ok(Self {
            pressure_weight,
            velocity_weight,
        })
    }

    /// Evaluate from RMS pressure and the three collocated RMS velocity components.
    ///
    /// # Errors
    /// Negative or nonfinite amplitudes, or nonfinite result.
    pub fn potential(self, p: Pressure<T>, v: [Velocity<T>; 3]) -> Result<Energy<T>> {
        let p = p.into_base();
        let v = v.map(Velocity::into_base);
        if !core::iter::once(p)
            .chain(v)
            .all(|x| x.is_finite() && x >= T::ZERO)
        {
            return Err(RayleighError::InvalidInput);
        }
        let mut u = self.pressure_weight * p * p;
        for component in v {
            u += self.velocity_weight * component * component;
        }
        if u.is_finite() {
            Ok(Energy::from_base(u))
        } else {
            Err(RayleighError::NonFinite)
        }
    }

    /// Peak complex phasors, p(t)=Re(P exp(-i omega t)); factor of 1/2
    /// in mean-square quantities is applied exactly once.
    ///
    /// # Errors
    /// Nonfinite amplitudes or nonfinite result.
    pub fn potential_phasor(
        self,
        p: Pressure<Complex<T>>,
        v: [Velocity<Complex<T>>; 3],
    ) -> Result<Energy<T>> {
        let rms = |z: Complex<T>| z.norm() / T::SQRT_2;
        self.potential(
            Pressure::from_base(rms(p.into_base())),
            v.map(|z| Velocity::from_base(rms(z.into_base()))),
        )
    }

    /// Evaluate the potential across a collocated RMS field on the existing
    /// Gaia-backed Kwavers grid. Output storage belongs to the caller.
    /// The method allocates no intermediate grids and does not silently
    /// substitute a pressure-only traveling-wave approximation for velocity.
    ///
    /// # Errors
    /// Invalid geometry, inconsistent array shapes, or invalid samples.
    /// Output may be partially written on a sample error.
    pub fn potential_field_into(
        self,
        grid: &Grid,
        pressure: Pressure<&Array3<T>>,
        velocity: Velocity<[&Array3<T>; 3]>,
        output: &mut Energy<Array3<T>>,
    ) -> Result<()> {
        grid.prepare_local_cell_lookup()
            .map_err(|_| RayleighError::InvalidInput)?;
        let pressure = pressure.into_base();
        let velocity = velocity.into_base();
        let output = output.as_base_mut();
        let shape = [grid.nx, grid.ny, grid.nz];
        if pressure.shape() != shape
            || output.shape() != shape
            || velocity.iter().any(|v| v.shape() != shape)
        {
            return Err(RayleighError::Shape);
        }
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let index = [i, j, k];
                    output[index] = self
                        .potential(
                            Pressure::from_base(pressure[index]),
                            velocity.map(|v| Velocity::from_base(v[index])),
                        )?
                        .into_base();
                }
            }
        }
        Ok(())
    }
}

/// Local force and Hessian of the conservative potential, in physical x/y/z order.
#[derive(Debug, Clone, Copy)]
pub struct LocalTrap<T = f64> {
    /// Negative potential gradient in newtons.
    pub force: [Force<T>; 3],
    /// Symmetric Hessian in newtons per metre.
    pub stiffness: [[SpringStiffness<T>; 3]; 3],
}

#[inline]
fn centered_gradient<T: RealField>(p: T, m: T, h: T) -> T {
    -(p - m) / T::from_f64(2.0) / h
}

/// Evaluate F=-grad U throughout the interior sample domain. Outputs are
/// three caller-owned arrays of shape (nx-2, ny-2, nz-2); index [0,0,0]
/// corresponds to input index [1,1,1]. Boundary derivatives are deliberately
/// not fabricated. No Hessian grids or intermediate allocations are needed.
///
/// # Errors
/// Invalid grid, incorrect shape or nonfinite result.
pub fn force_field_into<T: RealField>(
    grid: &Grid,
    potential: &Energy<Array3<T>>,
    output: &mut [Force<Array3<T>>; 3],
) -> Result<()> {
    grid.prepare_local_cell_lookup()
        .map_err(|_| RayleighError::InvalidInput)?;
    let potential = potential.as_base();
    let shape = [grid.nx, grid.ny, grid.nz];
    if shape.iter().any(|&n| n < 3) {
        return Err(RayleighError::Boundary);
    }
    let interior = shape.map(|n| n - 2);
    if potential.shape() != shape || output.iter().any(|v| v.as_base().shape() != interior) {
        return Err(RayleighError::Shape);
    }
    let h = grid.spacing_typed().map(|v| T::from_f64(v.into_base()));
    if !h.into_iter().all(positive) {
        return Err(RayleighError::InvalidInput);
    }
    for i in 0..interior[0] {
        for j in 0..interior[1] {
            for k in 0..interior[2] {
                let center = [i + 1, j + 1, k + 1];
                for axis in 0..3 {
                    let mut plus = center;
                    let mut minus = center;
                    plus[axis] += 1;
                    minus[axis] -= 1;
                    let f = centered_gradient(potential[plus], potential[minus], h[axis]);
                    if !f.is_finite() {
                        return Err(RayleighError::NonFinite);
                    }
                    output[axis].as_base_mut()[[i, j, k]] = f;
                }
            }
        }
    }
    Ok(())
}

/// Centered 19-point stencil on an anisotropic Cartesian grid.
/// No extrapolation, clamping, or periodic wrapping at boundaries.
/// Evaluate stiffness only at requested positions instead of allocating nine
/// complete volumes. Grid-node results are not a subvoxel equilibrium solve.
///
/// # Errors
/// Invalid shape or geometry, boundary sample, or nonfinite derivative.
pub fn local_trap_at<T: RealField>(
    grid: &Grid,
    potential: &Energy<Array3<T>>,
    center: [usize; 3],
) -> Result<LocalTrap<T>> {
    grid.prepare_local_cell_lookup()
        .map_err(|_| RayleighError::InvalidInput)?;
    let potential = potential.as_base();
    let shape = [grid.nx, grid.ny, grid.nz];
    if potential.shape() != shape {
        return Err(RayleighError::Shape);
    }
    for axis in 0..3 {
        if center[axis] == 0 || center[axis] >= shape[axis].saturating_sub(1) {
            return Err(RayleighError::Boundary);
        }
    }
    let h = grid.spacing_typed().map(|v| T::from_f64(v.into_base()));
    if !h.into_iter().all(positive) {
        return Err(RayleighError::InvalidInput);
    }
    let u = potential[center];
    let four = T::from_f64(4.0);
    let mut force = [T::ZERO; 3];
    let mut stiffness = [[T::ZERO; 3]; 3];
    for i in 0..3 {
        let mut plus = center;
        let mut minus = center;
        plus[i] += 1;
        minus[i] -= 1;
        let p = potential[plus];
        let m = potential[minus];
        force[i] = centered_gradient(p, m, h[i]);
        stiffness[i][i] = ((p - u) + (m - u)) / h[i] / h[i];
        for j in i + 1..3 {
            plus[j] += 1;
            minus[j] += 1;
            let pp = potential[plus];
            let mp = potential[minus];
            plus[j] -= 2;
            minus[j] -= 2;
            let pm = potential[plus];
            let mm = potential[minus];
            plus[j] += 1;
            minus[j] += 1;
            let mixed = ((pp - pm) - (mp - mm)) / four / h[i] / h[j];
            stiffness[i][j] = mixed;
            stiffness[j][i] = mixed;
        }
    }
    if !force
        .iter()
        .chain(stiffness.iter().flatten())
        .all(|x| x.is_finite())
    {
        return Err(RayleighError::NonFinite);
    }
    Ok(LocalTrap {
        force: force.map(Force::from_base),
        stiffness: stiffness.map(|r| r.map(SpringStiffness::from_base)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere<T: RealField>(radius: f64) -> Result<RayleighSphere<T>> {
        RayleighSphere::new(
            Length::from_base(T::from_f64(radius)),
            Frequency::from_base(T::from_f64(1e6)),
            MassDensity::from_base(T::from_f64(1000.0)),
            Velocity::from_base(T::from_f64(1500.0)),
            Dimensionless::from_base(T::from_f64(2.0)),
            Dimensionless::from_base(T::from_f64(0.5)),
        )
    }

    #[test]
    fn peak_and_rms_conventions() -> Result<()> {
        let s = sphere::<f64>(1e-5)?;
        let p = 1e5;
        let rms = s
            .potential(
                Pressure::from_base(p / core::f64::consts::SQRT_2),
                [Velocity::from_base(0.0); 3],
            )?
            .into_base();
        let peak = s
            .potential_phasor(
                Pressure::from_base(Complex::new(0.0, p)),
                [Velocity::from_base(Complex::new(0.0, 0.0)); 3],
            )?
            .into_base();
        // Analytic U = V * f1 * p_peak² / (4 rho c²).
        let expected = 2.327_105_669_325_773_7e-15;
        assert!((rms / expected - 1.0).abs() < 1e-14);
        assert!((peak / expected - 1.0).abs() < 1e-14);
        let s32 = sphere::<f32>(1e-5)?;
        let actual = s32
            .potential(
                Pressure::from_base(1e5 / core::f32::consts::SQRT_2),
                [Velocity::from_base(0.0); 3],
            )?
            .into_base();
        assert!((actual / expected as f32 - 1.0).abs() < 2e-6);
        Ok(())
    }

    #[test]
    fn finite_size_guard() {
        assert!(matches!(
            sphere::<f64>(0.0015),
            Err(RayleighError::OutsideRayleighRegime)
        ));
    }

    #[test]
    fn anisotropic_quadratic_field_and_mixed_stiffness() -> Result<()> {
        let grid = Grid::new(5, 5, 5, 0.001, 0.002, 0.003)
            .map_err(|_| RayleighError::InvalidInput)?;
        let mut u = Array3::from_elem([5, 5, 5], 0.0_f64);
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    let x = (i as f64 - 2.0) * grid.dx;
                    let y = (j as f64 - 2.0) * grid.dy;
                    let z = (k as f64 - 2.0) * grid.dz;
                    u[[i, j, k]] = x * x + 1.5 * y * y + 2.0 * z * z + 0.5 * x * y;
                }
            }
        }
        let u = Energy::from_base(u);
        let t = local_trap_at(&grid, &u, [2, 2, 2])?;
        let expected = [[2.0, 0.5, 0.0], [0.5, 3.0, 0.0], [0.0, 0.0, 4.0]];
        for (row, want) in t.stiffness.into_iter().zip(expected) {
            for (got, want) in row.into_iter().zip(want) {
                assert!((got.into_base() - want).abs() < 1e-12);
            }
        }
        assert_eq!(t.force.map(Force::into_base), [0.0; 3]);
        let mut force = core::array::from_fn(|_| Force::from_base(Array3::from_elem([3; 3], 0.0)));
        force_field_into(&grid, &u, &mut force)?;
        assert!((force[0].as_base()[[2, 1, 1]] + 0.002).abs() < 1e-14);
        assert!((force[1].as_base()[[2, 1, 1]] + 0.0005).abs() < 1e-14);
        assert!(matches!(
            local_trap_at(&grid, &u, [0, 2, 2]),
            Err(RayleighError::Boundary)
        ));
        Ok(())
    }

    #[test]
    fn field_consumes_all_velocity_components() -> Result<()> {
        let grid = Grid::uniform(3, 0.001).map_err(|_| RayleighError::InvalidInput)?;
        let s = sphere::<f64>(1e-5)?;
        let p = Array3::from_elem([3; 3], 1e5);
        let v = [1.0, 2.0, 3.0].map(|x| Array3::from_elem([3; 3], x));
        let mut u = Energy::from_base(Array3::from_elem([3; 3], 0.0));
        s.potential_field_into(
            &grid,
            Pressure::from_base(&p),
            Velocity::from_base([&v[0], &v[1], &v[2]]),
            &mut u,
        )?;
        let expected = 4.654_211_338_651_547e-15 - 1.256_637_061_435_917_4e-12 * 14.0;
        assert!((u.as_base()[[1, 1, 1]] - expected).abs() < 1e-25);
        Ok(())
    }

}
