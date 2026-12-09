//! Discrete-dispersion (symbol) analysis for staggered-grid FDTD
//! derivative stencils — the instrument of the Pinton (arXiv:
//! 2612.01936) DRP method, validated in the kwavers replication
//! (Stage 3: stencil symbols vs real-space application and leapfrog
//! eigenphases agree to < 1e-12; the dimension-trap test below
//! reproduces the paper's Table 3 bias).
//!
//! For a staggered derivative with axis taps `a_m` (m = 0..M-1), one
//! rhombus class `d22` (the (1,1) points) and optionally a second class
//! `d32` (the (2,2) points), the symbol of the derivative along axis j
//! on a plane wave with grid wavenumbers `theta` is
//!
//! ```text
//! S_j = sum_m a_m sin((m+1/2) theta_j)
//!     + 2 d22 sin(theta_j/2)   sum_{l != j} cos(theta_l)
//!     + 2 d32 sin(3 theta_j/2) sum_{l != j} cos(2 theta_l)
//! ```
//!
//! and the leapfrog dispersion relation is `sin(w dt / 2) = r * Sbar`
//! with `Sbar = |S|` and `r = c dt / dx`. The accumulated phase error
//! over 50 wavelengths is `dphi = 360 * 50 * (c_num / c - 1)` degrees.
//!
//! Consistency (zero-wavenumber sound speed exact) requires
//! `sum_m a_m (m+1/2) + (d-1) d22 + 3 (d-1) d32 = 1/2` in dimension d.
//! A coefficient set fitted for d = 2 violates this in a d = 3 solver
//! and biases the sound speed by exactly `2 * d22` at k -> 0 (the
//! "dimension trap", paper Table 3 / App. A) — the unit test below
//! reproduces the paper's +0.415% bias at r = 0.2 from that identity.
//!
//! This module is analysis-only: it scores coefficient sets before a
//! solver is built on them. It was verified against an independent
//! Python instrument (stencil application to lattice plane waves and
//! leapfrog eigenphases agree to < 1e-12; see the replica report).

use super::dense_table::DenseTable;

/// A staggered derivative coefficient set.
#[derive(Debug, Clone)]
pub struct StencilSet {
    /// Axis taps a_m, m = 0..M-1.
    pub a: Vec<f64>,
    /// (1,1) rhombus-class coefficient.
    pub d22: f64,
    /// (2,2) rhombus-class coefficient (0 for one-class sets).
    pub d32: f64,
}

impl StencilSet {
    /// Classical Taylor (Fornberg) staggered coefficients with M taps,
    /// from the moment conditions sum_m a_m (m+1/2)^(2j+1) = (1/2) d_j0
    /// (small dense solve, partial pivoting).
    pub fn taylor(m_taps: usize) -> Self {
        let m = m_taps;
        // A[j][i] = x_i^(2j+1), rhs = (1/2, 0, ..., 0)
        let mut a_mat = vec![vec![0.0; m]; m];
        let mut rhs = vec![0.0; m];
        rhs[0] = 0.5;
        for j in 0..m {
            for i in 0..m {
                let x = i as f64 + 0.5;
                a_mat[j][i] = x.powi(2 * j as i32 + 1);
            }
        }
        // Gaussian elimination with partial pivoting
        for col in 0..m {
            let mut piv = col;
            for r in col + 1..m {
                if a_mat[r][col].abs() > a_mat[piv][col].abs() {
                    piv = r;
                }
            }
            a_mat.swap(col, piv);
            rhs.swap(col, piv);
            let d = a_mat[col][col];
            for r in col + 1..m {
                let f = a_mat[r][col] / d;
                if f != 0.0 {
                    for c in col..m {
                        a_mat[r][c] -= f * a_mat[col][c];
                    }
                    rhs[r] -= f * rhs[col];
                }
            }
        }
        let mut a = vec![0.0; m];
        for i in (0..m).rev() {
            let mut s = rhs[i];
            for c in i + 1..m {
                s -= a_mat[i][c] * a[c];
            }
            a[i] = s / a_mat[i][i];
        }
        StencilSet {
            a,
            d22: 0.0,
            d32: 0.0,
        }
    }

    /// Left-hand side of the consistency condition in dimension `d`;
    /// must equal 1/2 for an unbiased set.
    pub fn lowk_sum(&self, d: usize) -> f64 {
        let axis: f64 = self
            .a
            .iter()
            .enumerate()
            .map(|(m, am)| am * (m as f64 + 0.5))
            .sum();
        axis + (d as f64 - 1.0) * self.d22 + 3.0 * (d as f64 - 1.0) * self.d32
    }

    /// Symbol components S_j at grid wavenumber vector `theta`.
    pub fn s_components(&self, theta: &[f64]) -> Vec<f64> {
        let d = theta.len();
        let mut out = vec![0.0; d];
        for j in 0..d {
            let mut s = 0.0;
            for (m, am) in self.a.iter().enumerate() {
                s += am * ((m as f64 + 0.5) * theta[j]).sin();
            }
            if self.d22 != 0.0 {
                let trans: f64 = (0..d).filter(|&l| l != j).map(|l| theta[l].cos()).sum();
                s += 2.0 * self.d22 * (theta[j] / 2.0).sin() * trans;
            }
            if self.d32 != 0.0 {
                let trans: f64 = (0..d)
                    .filter(|&l| l != j)
                    .map(|l| (2.0 * theta[l]).cos())
                    .sum();
                s += 2.0 * self.d32 * (1.5 * theta[j]).sin() * trans;
            }
            out[j] = s;
        }
        out
    }

    /// Sbar = |S|.
    pub fn sbar(&self, theta: &[f64]) -> f64 {
        self.s_components(theta)
            .iter()
            .map(|s| s * s)
            .sum::<f64>()
            .sqrt()
    }

    /// Numerical-to-physical sound-speed ratio for a wave of magnitude
    /// `theta_mag` propagating along unit vector `n`, at Courant `r`.
    pub fn cnum_over_c(&self, theta_mag: f64, n: &[f64], r: f64) -> f64 {
        let theta: Vec<f64> = n.iter().map(|ni| theta_mag * ni).collect();
        let sb = self.sbar(&theta);
        2.0 * (r * sb).asin() / (r * theta_mag)
    }

    /// Maximum of `Sbar` over the Brillouin zone `theta_j in [0, pi]`
    /// in dimension `d` — the quantity the stability condition
    /// (paper Eq. (12): `r * max Sbar <= 1`) is stated in.
    ///
    /// Computed by a grid search at `ngrid` points per axis followed by
    /// a pattern-search polish. This is an analysis bound, evaluated
    /// when coefficient tables are generated and when a set is
    /// validated, never inside a solver step.
    pub fn max_sbar(&self, d: usize, ngrid: usize) -> f64 {
        let mut best = 0.0f64;
        let mut best_theta = vec![0.0; d];
        let mut idx = vec![0usize; d];
        loop {
            let theta: Vec<f64> = idx
                .iter()
                .map(|&i| std::f64::consts::PI * (i as f64) / ((ngrid - 1) as f64))
                .collect();
            let v = self.sbar(&theta);
            if v > best {
                best = v;
                best_theta = theta;
            }
            // odometer increment over the d axes
            let mut axis = 0;
            loop {
                if axis == d {
                    // polish from the grid maximizer
                    let mut step = std::f64::consts::PI / ((ngrid - 1) as f64);
                    while step > 1e-10 {
                        let mut improved = false;
                        for j in 0..d {
                            for sgn in [-1.0, 1.0] {
                                let mut cand = best_theta.clone();
                                cand[j] = (cand[j] + sgn * step).clamp(0.0, std::f64::consts::PI);
                                let v = self.sbar(&cand);
                                if v > best {
                                    best = v;
                                    best_theta = cand;
                                    improved = true;
                                }
                            }
                        }
                        if !improved {
                            step *= 0.5;
                        }
                    }
                    return best;
                }
                idx[axis] += 1;
                if idx[axis] < ngrid {
                    break;
                }
                idx[axis] = 0;
                axis += 1;
            }
        }
    }

    /// Accumulated phase error in degrees over 50 wavelengths.
    pub fn dphi_deg(&self, ppw: f64, s: f64, n: &[f64], r: f64) -> f64 {
        let theta_mag = 2.0 * std::f64::consts::PI * s / ppw;
        360.0 * 50.0 * (self.cnum_over_c(theta_mag, n, r) - 1.0)
    }

    /// Phi(ppw): worst |dphi| over the +-50% band; in 2D over angles
    /// 0..45 deg, in 3D over the full octant (the paper's Sec. 3.1
    /// measure). `n_ang`/`n_band` are sampling densities.
    pub fn phi(&self, ppw: f64, d: usize, r: f64, n_ang: usize, n_band: usize) -> f64 {
        let mut worst = 0.0f64;
        let dirs = octant_directions(d, n_ang);
        for bi in 0..=n_band {
            let s = 0.5 + (bi as f64) / (n_band as f64);
            for n in dirs.iter_rows() {
                let v = self.dphi_deg(ppw, s, n, r).abs();
                if v > worst {
                    worst = v;
                }
            }
        }
        worst
    }
}

fn octant_directions(d: usize, n_ang: usize) -> DenseTable {
    let mut out = DenseTable::zeros(0, d);
    if d == 2 {
        for i in 0..=n_ang {
            let ang = (i as f64) / (n_ang as f64) * std::f64::consts::FRAC_PI_4;
            out.push_row(&[ang.cos(), ang.sin()])
                .expect("invariant: 2D octant rows match the table width");
        }
    } else {
        for i in 0..=n_ang {
            for j in 0..=n_ang {
                let th = (i as f64) / (n_ang as f64) * std::f64::consts::FRAC_PI_2;
                let ph = (j as f64) / (n_ang as f64) * std::f64::consts::FRAC_PI_2;
                out.push_row(&[th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()])
                    .expect("invariant: 3D octant rows match the table width");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dimension trap (paper Table 3 / App. A): a d = 2-consistent
    /// set carrying the paper's d22(0.2) = 0.00207415, evaluated as a
    /// d = 3 solver, must show the +0.415% bulk sound-speed bias; the
    /// k -> 0 limit of the bias is exactly 2 * d22.
    #[test]
    fn dimension_trap_reproduces_paper_bias() {
        let d22 = 0.00207415f64;
        let mut set = StencilSet::taylor(8);
        // enforce consistency in d = 2 with this d22 (Eq. 15)
        let rest: f64 = set
            .a
            .iter()
            .enumerate()
            .skip(1)
            .map(|(m, am)| am * (m as f64 + 0.5))
            .sum();
        set.a[0] = 2.0 * (0.5 - rest - d22);
        set.d22 = d22;
        assert!((set.lowk_sum(2) - 0.5).abs() < 1e-14);
        let bias_lim = 2.0 * set.lowk_sum(3) - 1.0;
        assert!((bias_lim - 0.0041483).abs() < 1e-9, "limit {bias_lim}");
        let on_axis =
            set.cnum_over_c(2.0 * std::f64::consts::PI / 512.0, &[1.0, 0.0, 0.0], 0.2) - 1.0;
        assert!((on_axis - 0.0041484).abs() < 2e-6, "ppw512 {on_axis}");
    }

    /// Taylor coefficients reproduce kwavers' shipped staggered sets
    /// (order 8 = M = 4 taps: 1225/1024, -245/3072, 49/5120, -5/7168).
    #[test]
    fn taylor_matches_kwavers_order8() {
        let set = StencilSet::taylor(4);
        let expect = [
            1225.0 / 1024.0,
            -245.0 / 3072.0,
            49.0 / 5120.0,
            -5.0 / 7168.0,
        ];
        for (got, want) in set.a.iter().zip(expect.iter()) {
            assert!((got - want).abs() < 1e-15, "{got} vs {want}");
        }
    }
}
