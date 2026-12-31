use super::images::IMAGES;
use complex_bessel::{hankel1_seq_into, Complex, Scaling};
use std::f64::consts::{FRAC_PI_2, PI};
pub(super) type Z = Complex<f64>;
pub(super) const I: Z = Z::new(0., 1.);
pub(super) const ZERO: Z = Z::new(0., 0.);
/// Horizontal coordinate and elevation above the ground.
pub type Point = [f64; 2];

/// Outgoing wavenumber and optional real, nonnegative ground impedance parameter.
#[derive(Clone, Copy, Debug)]
pub struct Medium {
    pub(super) k: f64,
    pub(super) eta: Option<f64>,
}
pub(super) fn checked(z: Z) -> Result<Z, &'static str> {
    if z.is_finite() {
        Ok(z)
    } else {
        Err("nonfinite Helmholtz potential")
    }
}
pub(super) fn free(z: f64) -> Z {
    Z::new(-libm::y0(z), libm::j0(z)) * 0.25
}
impl Medium {
    /// None selects free space. Zero selects a rigid plane.
    ///
    /// # Errors
    /// Rejects nonpositive wavenumbers, negative impedance and nonfinite inputs.
    pub fn new(k: f64, eta: Option<f64>) -> Result<Self, &'static str> {
        if !(k > 0. && k.is_finite()) || eta.is_some_and(|e| e < 0. || !e.is_finite()) {
            return Err("expected positive finite k and nonnegative finite eta");
        }
        Ok(Self { k, eta })
    }
    /// Signed-order reaction integral. h is the **sum** of source and target heights.
    /// The fixed normalized fit covers kz/eta through 268435456. Reject unsupported
    /// ratios before evaluating images. Use quadrature there instead.
    ///
    /// # Errors
    /// Rejects missing ground, invalid separation, orders above 64 and unsupported fit ranges.
    pub fn reaction(self, dx: f64, h: f64, s: i32) -> Result<Z, &'static str> {
        let n = s.unsigned_abs() as usize;
        if n > 64 {
            return Err("order outside scalar image range");
        }
        let mut row = [ZERO; 129];
        self.orders(dx, h, &mut row[..=2 * n])?;
        Ok(row[(n as i32 + s) as usize])
    }
    pub(super) fn orders(self, x: f64, h: f64, row: &mut [Z]) -> Result<(), &'static str> {
        let n = row.len() / 2;
        if !x.is_finite() || !h.is_finite() || h <= 0. || n > 768 {
            return Err("invalid image displacement or order");
        }
        let eta = self.eta.ok_or("no interface")?;
        if eta > 0. && (self.k + (45. + 3. * n as f64) / h) > 268435456. * eta {
            return Err("image fit range exceeded");
        }
        row.fill(ZERO);
        let mut hs = [ZERO; 769];
        // q=k(omega+1/omega)/2 and (q+eta)sigma=q-eta.
        // Seed the correction by DCIM and advance it in both directions
        // when the homogeneous roots are on the unit circle. This avoids
        // evaluating long complex-angle tails at high frequency.
        let recur = n >= 2 && eta > 0. && eta < 0.99 * self.k;
        // For positive orders use (-1)^s H_s exp(-is theta). For negative
        // orders H_-s=(-1)^s H_s cancels that sign. Never conjugate a complex height.
        let mut add = |y: Z, weight: Z, limit: usize, row: &mut [Z]| -> Result<(), &'static str> {
            let r = (y * y + x * x).sqrt();
            let z = r * self.k;
            if z.im > 700. + 2. * limit as f64 {
                return Ok(());
            }
            hankel1_seq_into(0., z, Scaling::Unscaled, &mut hs[..=limit])
                .map_err(|_| "complex Hankel sequence out of range")?;
            let step_p = (I * y - x) / r;
            let step_m = (I * y + x) / r;
            let mut a = weight * I * 0.25;
            let mut b = a;
            row[n] += a * hs[0];
            for j in 1..=limit {
                a *= step_p;
                b *= step_m;
                row[n + j] += a * hs[j];
                row[n - j] += b * hs[j];
            }
            Ok(())
        };
        add(Z::new(h, 0.), Z::new(1., 0.), n, row)?;
        // Only the central three direct terms are overwritten by the image
        // seeds. Subsequent direct terms stay in the row until consumed.
        let seeds = recur.then(|| [row[n - 1], row[n], row[n + 1]]);
        if eta > 0. {
            for &(a, b, c, d) in IMAGES {
                add(
                    Z::new(h - b / eta, a / eta),
                    Z::new(c, d),
                    if recur { 1 } else { n },
                    row,
                )?;
            }
        }
        if let Some([minus, center, plus]) = seeds {
            for (positive, mut current) in [(false, minus), (true, plus)] {
                let mut previous = center;
                for j in 1..n {
                    let (a, b, c) = if positive {
                        (n + j - 1, n + j, n + j + 1)
                    } else {
                        (n - j + 1, n - j, n - j - 1)
                    };
                    let next = row[c];
                    row[c] = next + (previous - row[a]) - (2. * eta / self.k) * (current + row[b]);
                    previous = current;
                    current = next;
                }
            }
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err("image series overflow");
        }
        Ok(())
    }
    /// Independent composite Gauss rule on the propagating angle and
    /// both hyperbolic tails. Increase panels to check convergence.
    ///
    /// # Errors
    /// Rejects invalid inputs, missing ground, unresolved tails and nonfinite results.
    pub fn quadrature(self, x: f64, h: f64, s: i32, panels: usize) -> Result<Z, &'static str> {
        if s.unsigned_abs() > 64 || panels == 0 || !x.is_finite() || !(h > 0. && h.is_finite()) {
            return Err("invalid Sommerfeld quadrature input");
        }
        let eta = self.eta.ok_or("no interface")?;
        let k = self.k;
        let sigma = |q: Z| (q - eta) / (q + eta);
        let mut end = 1_f64;
        while k * h * end.sinh() < 50. + f64::from(s.abs()) * end {
            end += 0.5;
            if end > 80. {
                return Err("unresolved evanescent tail");
            }
        }
        let mut acc = ZERO;
        let rule = super::super::singular::UnitGaussLegendre::new(8)
            .map_err(|_| "Gauss rule unavailable")?;
        for j in 0..panels {
            for &(u, w) in &rule.points {
                let t = (j as f64 + u) / panels as f64;
                let angle = PI * t - FRAC_PI_2;
                let theta = FRAC_PI_2 * angle.sin();
                let q = k * theta.cos();
                let phase = k * x * theta.sin() + q * h + f64::from(s) * theta;
                let mut sum = I
                    * PI
                    * FRAC_PI_2
                    * angle.cos()
                    * Z::from_polar(1., phase)
                    * sigma(Z::new(q, 0.));
                let v = end * t * t;
                let z = k * v.sinh();
                for sign in [-1., 1.] {
                    let scale = (sign * f64::from(s) * v - z * h).exp();
                    sum += 2.
                        * t
                        * end
                        * sigma(I * z)
                        * Z::from_polar(
                            scale,
                            sign * (k * x * v.cosh() + f64::from(s) * FRAC_PI_2),
                        );
                }
                acc += sum * w;
            }
        }
        checked(acc / (4. * PI * panels as f64))
    }
}
