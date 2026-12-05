use kwavers_grid::Grid;
use leto::Array3;
use moirai_parallel::{enumerate_mut_with, Adaptive};

use super::SpectralCorrectionMethod;
use kwavers_core::constants::numerical::TWO_PI;

/// Dispatch to the selected spectral correction method.
///
/// All five methods compute kappa as a 3D array of correction factors applied
/// to spectral derivatives.  Each element is independent of its neighbours, so
/// every function routes dense standard-layout arrays through Moirai's adaptive
/// traversal policy over the grid volume.
#[allow(deprecated)] // the dispatch must keep serving the deprecated alias variants
pub fn compute_spectral_correction_dispatch(
    grid: &Grid,
    method: SpectralCorrectionMethod,
    dt: f64,
    c_ref: f64,
    cfl_number: f64,
    max_correction: f64,
) -> Array3<f64> {
    match method {
        SpectralCorrectionMethod::ExactDispersion => {
            compute_exact_dispersion_correction(grid, dt, c_ref, max_correction)
        }
        SpectralCorrectionMethod::Treeby2010 => {
            compute_treeby2010_correction(grid, dt, c_ref, cfl_number, max_correction)
        }
        SpectralCorrectionMethod::LiuPSTD => {
            compute_liu_pstd_correction(grid, dt, c_ref, max_correction)
        }
        SpectralCorrectionMethod::LowDispersionPSTD => {
            compute_low_dispersion_pstd_correction(grid, dt, c_ref, max_correction)
        }
        SpectralCorrectionMethod::SincSpatial => compute_sinc_spatial_correction(grid),
    }
}

#[inline]
fn dense_indices(index: usize, ny: usize, nz: usize) -> (usize, usize, usize) {
    let plane = ny * nz;
    let i = index / plane;
    let rem = index % plane;
    let j = rem / nz;
    let k = rem % nz;
    (i, j, k)
}

fn fill_spectral_correction(
    kappa: &mut Array3<f64>,
    compute: impl Fn(usize, usize, usize) -> f64 + Copy + Send + Sync,
) {
    let [_nx, ny, nz] = kappa.shape();
    {
        if let Some(values) = kappa.as_slice_mut() {
            enumerate_mut_with::<Adaptive, _, _>(values, |index, value| {
                let (i, j, k) = dense_indices(index, ny, nz);
                *value = compute(i, j, k);
            });
            return;
        }
    }

    let [nx, ny, nz] = kappa.shape();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                kappa[[i, j, k]] = compute(i, j, k);
            }
        }
    }
}

/// Clamp a kappa array into `(0, 1]`: the exact sinc correction satisfies
/// `0 < κ ≤ 1` throughout the stable CFL envelope, and the deprecated alias
/// variants guarantee that range structurally, independent of the caller's
/// `max_correction` safety clamp.
fn clamp_kappa_to_unit_interval(kappa: Array3<f64>) -> Array3<f64> {
    kappa.mapv(|v| v.clamp(f64::MIN_POSITIVE, 1.0))
}

/// Exact dispersion correction — **deprecated alias** of the Treeby & Cox
/// (2010) sinc correction (issue #1257).
///
/// The historical implementation formed `κ = ω_phys/ω_num` from the
/// *finite-difference* modified wavenumber `k_mod = 2·sin(k·dx/2)/dx`. That
/// compensates a stencil error spectral derivatives do not have: at 4 points
/// per wavelength it over-corrects by ~10 %, and near Nyquist at CFL 0.5 the
/// resulting `κ·x > 1` is unstable. The exact correction for the leapfrog
/// k-space scheme is `κ = sinc(c_ref·dt·|k|/2)` (Treeby & Cox 2010, Eq. 18),
/// which this now computes, clamped to `(0, 1]`.
fn compute_exact_dispersion_correction(
    grid: &Grid,
    dt: f64,
    c_ref: f64,
    max_correction: f64,
) -> Array3<f64> {
    clamp_kappa_to_unit_interval(compute_treeby2010_correction(
        grid,
        dt,
        c_ref,
        0.0,
        max_correction,
    ))
}

/// Treeby & Cox 2010 k-space correction κ = sinc(c_ref·dt·|k|/2).
///
/// This is the canonical kappa derived in Treeby B. E. & Cox B. T. (2010),
/// "Modeling power law absorption and dispersion for acoustic propagation
/// using the fractional Laplacian," J. Acoust. Soc. Am. 127(5) 2741-2748,
/// Eq. 18. With this kappa applied to the spatial derivative `i·k`, the
/// leapfrog k-space scheme reproduces the EXACT analytical wave-equation
/// update step for plane waves at `c = c_ref`:
///
/// ```text
/// p^{n+1} - 2*p^n + p^{n-1} = -4*sin^2(c*dt*|k|/2) * p^n   (in k-space)
/// ```
///
/// which matches the exact solution `p(t±dt) = exp(±i·c·|k|·dt) · p(t)`.
///
/// **Reference implementation**: k-wave-python's `kspace_solver.py` line 389:
///     `self.kappa = xp.sinc((self.c_ref * k_mag * self.dt / 2) / np.pi)`
///
/// where numpy's `sinc(x) = sin(πx)/(πx)`, so passing `(arg)/π` recovers the
/// unnormalised `sin(arg)/arg`. Equivalent to `sin(c·k·dt/2)/(c·k·dt/2)`.
fn compute_treeby2010_correction(
    grid: &Grid,
    dt: f64,
    c_ref: f64,
    _cfl: f64,
    max_correction: f64,
) -> Array3<f64> {
    let mut kappa = grid.array_fill(1.0);
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let (dx, dy, dz) = (grid.dx, grid.dy, grid.dz);

    fill_spectral_correction(&mut kappa, |i, j, k| {
        let kx = compute_wavenumber_component(i, nx, dx);
        let ky = compute_wavenumber_component(j, ny, dy);
        let kz = compute_wavenumber_component(k, nz, dz);

        let k_phys = kz.mul_add(kz, kx.mul_add(kx, ky * ky)).sqrt();
        if k_phys <= 0.0 {
            return 1.0;
        }

        // arg = c_ref · dt · |k_phys| / 2
        // kappa = sinc(arg) = sin(arg) / arg  (unnormalised)
        let arg = 0.5 * c_ref * dt * k_phys;
        let correction = if arg.abs() < 1e-12 {
            1.0 // L'Hôpital: lim sin(x)/x = 1
        } else {
            arg.sin() / arg
        };
        correction.min(max_correction).max(1.0 / max_correction)
    });

    kappa
}

/// Liu (1995) PSTD k-space correction — **deprecated alias** of the Treeby &
/// Cox (2010) sinc correction (issue #1257).
///
/// The historical factor (`κ = 1 + (c·dt/dx)²·(k·dx)²/24` below Nyquist,
/// `κ = 1/sinc(k·dx/2)` above) exceeds 1 and *grows* with `k` — the opposite
/// direction of the exact correction `κ = sinc(c_ref·dt·|k|/2) ≤ 1` — and
/// reaches `κ·x > 1` near Nyquist at CFL 0.5. It now computes the exact sinc
/// correction, clamped to `(0, 1]`.
///
/// Reference: Liu Y (1995). Geophysics 60(4), 1038–1042. DOI: 10.1190/1.1443854
fn compute_liu_pstd_correction(
    grid: &Grid,
    dt: f64,
    c_ref: f64,
    max_correction: f64,
) -> Array3<f64> {
    clamp_kappa_to_unit_interval(compute_treeby2010_correction(
        grid,
        dt,
        c_ref,
        0.0,
        max_correction,
    ))
}

/// Low-dispersion PSTD correction — **deprecated alias** of the Treeby & Cox
/// (2010) sinc correction (issue #1257).
///
/// The historical factor `κ = c·dt·|k| / (2·sin(c·dt·|k|/2)) = x/sin(x)` is
/// the *reciprocal* of the leapfrog correction: the k-space leapfrog scheme
/// needs the derivative multiplied by `sinc(c·dt·|k|/2) = sin(x)/x ≤ 1`, not
/// divided by it. (The old doc's "cancellation theorem" was backwards: with
/// `κ = sinc`, the leapfrog update reproduces `exp(±i·c·|k|·dt)` exactly —
/// see [`compute_treeby2010_correction`].) It now computes the exact sinc
/// correction, clamped to `(0, 1]`.
fn compute_low_dispersion_pstd_correction(
    grid: &Grid,
    dt: f64,
    c_ref: f64,
    max_correction: f64,
) -> Array3<f64> {
    clamp_kappa_to_unit_interval(compute_treeby2010_correction(
        grid,
        dt,
        c_ref,
        0.0,
        max_correction,
    ))
}

/// Sinc spatial correction: 1 / sinc(kx·dx/2) × 1/sinc(ky·dy/2) × 1/sinc(kz·dz/2).
///
/// Corrects for the sinc-like spectral response of a nearest-neighbour grid
/// interpolation or zero-order-hold source injection.  Each axis contributes
/// an independent sinc factor; the correction is their product.
///
/// ## Theorem (axis-independence)
///
/// Because the correction factorises over axes, the product-form computation
/// `1 / (sinc_x · sinc_y · sinc_z)` is mathematically equivalent to
/// three independent 1D sinc corrections applied sequentially.  The dense
/// Moirai traversal is therefore correct by independence of axes.
fn compute_sinc_spatial_correction(grid: &Grid) -> Array3<f64> {
    let mut kappa = grid.array_fill(1.0);
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let (dx, dy, dz) = (grid.dx, grid.dy, grid.dz);

    fill_spectral_correction(&mut kappa, |i, j, k| {
        let kx = compute_wavenumber_component(i, nx, dx);
        let ky = compute_wavenumber_component(j, ny, dy);
        let kz = compute_wavenumber_component(k, nz, dz);

        let sinc_x = if kx.abs() > 1e-12 {
            let arg = kx * dx / 2.0;
            arg.sin() / arg
        } else {
            1.0
        };
        let sinc_y = if ky.abs() > 1e-12 {
            let arg = ky * dy / 2.0;
            arg.sin() / arg
        } else {
            1.0
        };
        let sinc_z = if kz.abs() > 1e-12 {
            let arg = kz * dz / 2.0;
            arg.sin() / arg
        } else {
            1.0
        };

        1.0 / (sinc_x * sinc_y * sinc_z)
    });

    kappa
}

/// Compute the signed wavenumber component for FFT bin `index` in a domain of
/// `n` points with grid spacing `dx`.
///
/// ## Formula (standard DFT wavenumber layout)
///
/// ```text
/// k\[n\]  = 2π·n / (N·dx)          for n = 0, 1, …, N/2
/// k\[n\]  = 2π·(n − N) / (N·dx)    for n = N/2+1, …, N−1
/// ```
///
/// This is the standard FFT wavenumber ordering where bins 0..N/2 are
/// non-negative frequencies and bins N/2+1..N−1 are negative frequencies.
#[inline]
pub(super) fn compute_wavenumber_component(index: usize, n: usize, dx: f64) -> f64 {
    if index <= n / 2 {
        TWO_PI * index as f64 / (n as f64 * dx)
    } else {
        TWO_PI * (index as f64 - n as f64) / (n as f64 * dx)
    }
}

/// Apply the pre-computed kappa correction to a complex spectral field in-place.
///
/// ## Theorem (race-freedom)
///
/// Each element of `field_k` is multiplied by the corresponding scalar in
/// `kappa`; no two Moirai tasks share a memory location.
///
/// # Panics
///
/// Panics if a caller-supplied shape or an internal solver state violates
/// the precondition required by this operation.
pub fn apply_correction(field_k: &mut Array3<eunomia::Complex<f64>>, kappa: &Array3<f64>) {
    assert_eq!(
        field_k.shape(),
        kappa.shape(),
        "spectral correction shape mismatch: field {:?}, kappa {:?}",
        field_k.shape(),
        kappa.shape()
    );

    if field_k.view().is_contiguous() && kappa.view().is_contiguous() {
        if let (Some(field_values), Some(kappa_values)) = (field_k.as_slice_mut(), kappa.as_slice())
        {
            enumerate_mut_with::<Adaptive, _, _>(field_values, |index, value| {
                *value *= kappa_values[index];
            });
            return;
        }
    }

    let [nx, ny, nz] = field_k.shape();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                field_k[[i, j, k]] *= kappa[[i, j, k]];
            }
        }
    }
}
