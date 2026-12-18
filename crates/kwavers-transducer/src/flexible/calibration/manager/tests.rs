//! Regression tests for [`CalibrationManager`].

use super::CalibrationManager;
use leto::Array2;

/// Deterministic standard-normal samples (xorshift64* + Box–Muller), so the
/// tracking tests do not depend on a random-number crate.
struct Gaussian(u64);

impl Gaussian {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn sample(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// #1356: with the discrete white-noise-acceleration `Q` (Bar-Shalom, Li &
/// Kirubarajan 2001, §6.3.2, eq. 6.3.2-4) the filter tracks a
/// piecewise-constant-velocity element (0.01 m/s that reverses at 5 s) at
/// 100 Hz better than the raw 0.1 mm measurements. With every `Q` entry scaled
/// by dt⁴ the velocity froze and the filtered error was ≈ 5× the raw error.
#[test]
fn kalman_filter_beats_raw_measurements_on_constant_velocity_track() {
    let dt = 0.01;
    let sigma = 1e-4_f64;
    let mut noise = Gaussian(0x9E37_79B9_7F4A_7C15);
    let mut manager = CalibrationManager::new();
    let (mut raw_sq, mut filtered_sq, mut count) = (0.0_f64, 0.0_f64, 0.0_f64);
    for step in 1..=1000 {
        let t = dt * f64::from(step);
        let truth = if t < 5.0 {
            0.01 * t
        } else {
            0.01f64.mul_add(-(t - 5.0), 0.05)
        };
        let mut measured = Array2::zeros([1, 3]);
        measured[[0, 0]] = sigma.mul_add(noise.sample(), truth);
        measured[[0, 1]] = sigma * noise.sample();
        measured[[0, 2]] = sigma * noise.sample();
        let filtered = manager
            .process_external_tracking(&measured, sigma, t)
            .expect("tracking update");
        if t >= 1.0 {
            raw_sq += (measured[[0, 0]] - truth).powi(2);
            filtered_sq += (filtered[[0, 0]] - truth).powi(2);
            count += 1.0;
        }
    }
    let raw = (raw_sq / count).sqrt();
    let filtered = (filtered_sq / count).sqrt();
    assert!(
        filtered < raw,
        "filtered RMS {filtered} m must be below raw RMS {raw} m"
    );
}
