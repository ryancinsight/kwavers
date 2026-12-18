//! kwavers#1451 (partial): physical wavenumber → bin with the grid spacing and
//! one unshifted FFT convention. The `|ω|` ramp test pins the heuristic
//! kernel's behaviour; it is not the 3D reference kernel.

use super::*;

fn signed_bin(i: usize, n: usize) -> i64 {
    if i <= n / 2 {
        i as i64
    } else {
        i as i64 - n as i64
    }
}

/// 1 MHz in water on a 0.1 mm grid has k/2π ≈ 667 cycles/m, i.e. at most
/// 667·64·1e-4 ≈ 4.3 bins from DC. Without the spacing the bins wrap mod n
/// across the whole axis.
#[test]
fn one_megahertz_lands_within_five_bins_of_dc() {
    let n = 64;
    let (fs, n_time) = (20.0e6, 500); // df = 40 kHz, bin 25 = 1 MHz
    let recon = FourierReconstructor::new([n; 3], [1.0e-4; 3], 1500.0, fs);
    let n_freq = n_time / 2 + 1;
    let mut spectrum = Array2::zeros((n_freq, 180));
    for a in 0..180 {
        spectrum[[25, a]] = Complex64::new(1.0, 0.0);
    }
    let mut k_space = LetoArray3::zeros([n; 3]);
    recon
        .add_to_k_space(&mut k_space, &spectrum, &[1.0e-3, 2.0e-3, 0.0], n_time)
        .unwrap();
    let mut occupied = 0;
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                if k_space[[ix, iy, iz]].norm() > 0.0 {
                    occupied += 1;
                    for (i, axis) in [(ix, "x"), (iy, "y"), (iz, "z")] {
                        assert!(signed_bin(i, n).abs() <= 5, "{axis} bin {i}");
                    }
                }
            }
        }
    }
    assert!(occupied > 0);
}

/// A DC-only spectrum must invert to a constant image, not the
/// (−1)^{i+j+k} Nyquist checkerboard of a shifted filter fed to an
/// unshifted inverse FFT.
#[test]
fn dc_spectrum_inverts_to_a_constant_on_an_anisotropic_grid() {
    let dims = [8, 6, 4];
    let recon = FourierReconstructor::new(dims, [1.0e-4, 2.0e-4, 5.0e-5], 1500.0, 1.0e7);
    let mut k_space = LetoArray3::zeros(dims);
    k_space[[0, 0, 0]] = Complex64::new(192.0, 0.0);
    recon.apply_k_space_filter(&mut k_space);
    let image = recon.inverse_fourier_transform(&k_space).unwrap();
    for value in image.iter() {
        assert!((value - 1.0).abs() < 1e-12, "{value}");
    }
}

/// The ramp is real and even: a cosine trace comes back as a scaled cosine
/// (`iω` would turn it into a sine).
#[test]
fn ramp_filter_scales_a_cosine_without_phase_shift() {
    let (n, k) = (64, 8);
    let recon = FourierReconstructor::new([4; 3], [1.0e-4; 3], 1500.0, 1.0e7);
    let wave: Vec<f64> = (0..n)
        .map(|i| (TWO_PI * (k * i) as f64 / n as f64).cos())
        .collect();
    let signal = Array1::from_vec(n, wave.clone()).unwrap();
    let out = recon.apply_ramp_filter(&signal);
    let gain = 2.0 * k as f64 / n as f64;
    for (o, w) in out.iter().zip(wave) {
        assert!((o - gain * w).abs() < 1e-10);
    }
}
