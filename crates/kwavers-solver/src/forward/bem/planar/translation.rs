//! Scaled cylindrical harmonics and level-local translation plans.
//! B_m(d) = J_m(k|d|) exp(i m arg d). In the generating function,
//! target coefficients multiply omega^m and source coefficients use -d.
//! Thus T[t,s] = I_(t+s); reversing the source gives a convolution.
use super::spectral::{Medium, Point, I, Z, ZERO};
use apollo::{Complex64 as A, FftPlan1D, Shape1D};
use complex_bessel::{besselj_seq_into, Scaling};

pub(super) fn basis(k: f64, [x, y]: Point, b: &mut [Z]) -> Result<(), &'static str> {
    let p = b.len() / 2;
    let r = x.hypot(y);
    if r == 0. {
        b.fill(ZERO);
        b[p] = Z::new(1., 0.);
        return Ok(());
    }
    besselj_seq_into(0., Z::new(k * r, 0.), Scaling::Unscaled, &mut b[p..])
        .map_err(|_| "Bessel sequence out of range")?;
    let step = Z::new(x / r, y / r);
    let mut phase = Z::new(1., 0.);
    for j in 1..=p {
        phase *= step;
        b[p + j] *= phase;
        b[p - j] = parity(j) * b[p + j].conj();
    }
    Ok(())
}
fn parity(i: usize) -> f64 {
    if i % 2 == 0 {
        1.
    } else {
        -1.
    }
}
pub(super) struct Level {
    pub side: usize,
    pub width: f64,
    pub scale: Vec<f64>,
    pub up: Vec<Z>,
    pub local: Vec<Z>,
    pub active: Vec<bool>,
    shifts: Vec<Vec<Z>>,
    table: Vec<Option<Translation>>,
    fft: FftPlan1D<f64>,
    buffer: Vec<A>,
}
enum Translation {
    Dense(Vec<Z>),
    Spectrum(Vec<A>),
}

impl Level {
    pub fn new(
        m: Medium,
        side: usize,
        width: f64,
        digits: usize,
        parent: Option<&Self>,
        fixed: Option<usize>,
    ) -> Result<Self, &'static str> {
        let kw = m.k * width;
        let p = fixed.unwrap_or_else(|| (0.81 * kw + 3.7 * digits as f64 + 2.).ceil() as usize);
        if !(1..=380).contains(&p) {
            return Err("wavenumber or requested order outside plan range");
        }
        let n = 2 * p + 1;
        let size = (4 * p + 1).next_power_of_two();
        let fft = FftPlan1D::new(Shape1D::new(size).map_err(|_| "invalid FFT size")?);
        let scale: Vec<_> = (0..n)
            .map(|i| libm::yn(i.abs_diff(p) as i32, kw).abs().max(1.))
            .collect();
        if scale.iter().any(|v| !v.is_finite()) {
            return Err("unrepresentable low-frequency scale");
        }
        let mut shifts = Vec::new();
        if let Some(pa) = parent {
            let q = pa.scale.len() / 2;
            let mut b = vec![ZERO; 2 * (p + q) + 1];
            for j in 0..4 {
                let delta = |bit| {
                    if j & bit == 0 {
                        0.5 * width
                    } else {
                        -0.5 * width
                    }
                };
                basis(m.k, [delta(1), delta(2)], &mut b)?;
                let mut matrix = Vec::with_capacity(n * (2 * q + 1));
                for (i, &g) in pa.scale.iter().enumerate() {
                    for (l, &h) in scale.iter().enumerate() {
                        matrix.push(b[i + 2 * p - l] * (g / h));
                    }
                }
                shifts.push(matrix);
            }
        }
        let mut table = Vec::new();
        // Both parent boxes must be neighbours. Mirrored sources are in
        // rows -1,-2,... so image translations only occur for dy >= 1.
        for image in [false, true] {
            for dy in -3_i32..=3 {
                for dx in -3_i32..=3 {
                    if (dx.abs() <= 1 && dy.abs() <= 1)
                        || dx.unsigned_abs() as usize >= side
                        || (!image && dy.unsigned_abs() as usize >= side)
                        || (image && (dy < 1 || m.eta.is_none()))
                    {
                        table.push(None);
                        continue;
                    }
                    let x = f64::from(dx) * width;
                    let h = f64::from(dy) * width;
                    let mut row = vec![ZERO; 4 * p + 1];
                    if image {
                        m.orders(x, h, &mut row)?;
                    } else {
                        let r = x.hypot(h);
                        let z = m.k * r;
                        let mut a = I * 0.25;
                        let mut b = a;
                        for j in 0..=2 * p {
                            let v = Z::new(libm::jn(j as i32, z), libm::yn(j as i32, z));
                            row[2 * p + j] = v * a;
                            row[2 * p - j] = v * b;
                            a *= Z::new(-x / r, h / r);
                            b *= Z::new(x / r, h / r);
                        }
                    }
                    if row.iter().any(|v| !v.is_finite()) {
                        return Err("M2L row overflow");
                    }
                    // Only use circular convolution where there is no large
                    // Hankel tail to amplify FFT roundoff. Pad to avoid aliasing.
                    let t = if p >= 25 && row.iter().all(|z| z.norm() < 30.) {
                        let mut v = vec![A::ZERO; size];
                        for (dst, z) in v.iter_mut().zip(row) {
                            *dst = A::new(z.re, z.im);
                        }
                        fft.forward_complex_slice_inplace(&mut v);
                        Translation::Spectrum(v)
                    } else {
                        let mut v = Vec::with_capacity(n * n);
                        for i in 0..n {
                            for j in 0..n {
                                v.push(row[i + j] / scale[i] / scale[j]);
                            }
                        }
                        Translation::Dense(v)
                    };
                    table.push(Some(t));
                }
            }
        }
        let len = side * side * n;
        Ok(Self {
            side,
            width,
            scale,
            shifts,
            table,
            fft,
            buffer: vec![A::ZERO; size],
            up: vec![ZERO; len],
            local: vec![ZERO; len],
            active: vec![false; side * side],
        })
    }
    pub fn center(&self, j: usize) -> Point {
        [
            ((j % self.side) as f64 + 0.5) * self.width,
            ((j / self.side) as f64 + 0.5) * self.width,
        ]
    }
    pub fn parent(&self, id: usize) -> (usize, usize) {
        let x = id % self.side;
        let y = id / self.side;
        ((y / 2) * (self.side / 2) + x / 2, x % 2 + 2 * (y % 2))
    }
    pub fn shift(&mut self, pa: &mut Self, upward: bool) {
        let n = self.scale.len();
        let l = pa.scale.len();
        for (id, &active) in self.active.iter().enumerate() {
            if !active {
                continue;
            }
            let (parent, q) = self.parent(id);
            pa.active[parent] = true;
            let matrix = &self.shifts[q];
            for (i, row) in matrix.chunks_exact(n).enumerate() {
                let k = parent * l + i;
                if upward {
                    let mut sum = ZERO;
                    for (&z, &v) in row.iter().zip(&self.up[id * n..]) {
                        sum += z * v;
                    }
                    pa.up[k] += sum;
                } else {
                    // L2L uses the opposite displacement to M2M.
                    let v = pa.local[k] * parity(i + l / 2 + n / 2);
                    for (j, (&z, dst)) in row.iter().zip(&mut self.local[id * n..]).enumerate() {
                        *dst += z * v * parity(j);
                    }
                }
            }
        }
    }
    pub fn translate(&mut self, image: bool) {
        let n = self.scale.len();
        let side = self.side as i32;
        let mut src = [ZERO; 761];
        for id in 0..self.active.len() {
            if !self.active[id] {
                continue;
            }
            let x = id as i32 % side;
            let y = id as i32 / side;
            if image && y >= 2 {
                continue;
            }
            let dst = &mut self.local[id * n..(id + 1) * n];
            for sy in y / 2 * 2 - 2..=y / 2 * 2 + 3 {
                let yy = if image { -sy - 1 } else { sy };
                if !(0..side).contains(&yy) {
                    continue;
                }
                for sx in (x / 2 * 2 - 2).max(0)..=(x / 2 * 2 + 3).min(side - 1) {
                    let j = (yy * side + sx) as usize;
                    if !self.active[j] {
                        continue;
                    }
                    let slot =
                        (if image { 49 } else { 0 }) + ((y - sy + 3) * 7 + x - sx + 3) as usize;
                    let Some(t) = &self.table[slot] else { continue };
                    let input = &self.up[j * n..(j + 1) * n];
                    let input = if image {
                        for (i, &z) in input.iter().rev().enumerate() {
                            src[i] = z * parity(i + n / 2);
                        }
                        &src[..n]
                    } else {
                        input
                    };
                    match t {
                        Translation::Dense(a) => {
                            for (out, row) in dst.iter_mut().zip(a.chunks_exact(n)) {
                                let mut s = ZERO;
                                for (&a, &b) in row.iter().zip(input) {
                                    s += a * b;
                                }
                                *out += s;
                            }
                        }
                        Translation::Spectrum(spec) => {
                            let b = &mut self.buffer;
                            b.fill(A::ZERO);
                            let l = b.len();
                            for (i, (&v, &g)) in input.iter().zip(&self.scale).enumerate() {
                                b[(l - i) % l] = A::new(v.re / g, v.im / g);
                            }
                            self.fft.forward_complex_slice_inplace(b);
                            for (z, &w) in b.iter_mut().zip(spec) {
                                *z *= w;
                            }
                            self.fft.inverse_complex_slice_inplace(b);
                            for ((out, v), &g) in dst.iter_mut().zip(b).zip(&self.scale) {
                                *out += Z::new(v.re, v.im) / g;
                            }
                        }
                    }
                }
            }
        }
    }
}
