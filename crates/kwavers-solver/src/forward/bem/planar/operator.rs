use super::super::singular::UnitGaussLegendre;
use super::{
    spectral::{free, I, Z, ZERO},
    translation::{basis, Level},
    Medium, Point, Segment,
};
use athena_core_complex::{Complex64 as C, ComplexLinearOperator, ComplexWorkspaceError as Error};
use std::cell::RefCell;

/// Uniform quadtree for point interactions (omit the free-space self term)
/// or constant-panel exterior combined-field collocation. The input order is
/// preserved. One plan owns reusable moment and local buffers for one solve.
pub struct Wideband {
    medium: Medium,
    points: Vec<Point>,
    segments: Option<Vec<Segment>>,
    bins: Vec<Vec<usize>>,
    rule: UnitGaussLegendre,
    levels: RefCell<Vec<Level>>,
}

impl Wideband {
    /// Construct a point plan on [0,extent]^2. Accuracy is a design target,
    /// not an a posteriori error bound. Qualify unusual distributions separately.
    pub fn points(
        m: Medium,
        points: Vec<Point>,
        extent: f64,
        tol: f64,
    ) -> Result<Self, &'static str> {
        Self::build(m, points, None, extent, tol, None)
    }
    /// Use a single expansion order at all levels for convergence experiments.
    pub fn fixed_order(
        m: Medium,
        points: Vec<Point>,
        extent: f64,
        p: usize,
    ) -> Result<Self, &'static str> {
        Self::build(m, points, None, extent, 1e-6, Some(p))
    }
    /// Plan for 1/2 + D - ik S. Resolve each wavelength and each narrow gap
    /// with the input mesh. The exterior trace assumes counterclockwise edges.
    pub fn panels(
        m: Medium,
        edges: Vec<Segment>,
        extent: f64,
        tol: f64,
    ) -> Result<Self, &'static str> {
        let points = edges.iter().map(|e| e.mid).collect();
        Self::build(m, points, Some(edges), extent, tol, None)
    }
    fn build(
        m: Medium,
        points: Vec<Point>,
        segments: Option<Vec<Segment>>,
        extent: f64,
        tol: f64,
        fixed: Option<usize>,
    ) -> Result<Self, &'static str> {
        if points.is_empty()
            || !(extent > 0. && extent.is_finite())
            || !(1e-10..=1e-4).contains(&tol)
            || points.iter().any(|p| {
                p.iter().any(|x| !(0. ..=extent).contains(x)) || (m.eta.is_some() && p[1] == 0.)
            })
        {
            return Err("invalid square, tolerance or point");
        }
        let mut side = 4usize;
        while side < 512 && points.len() > side * side * 32 {
            side *= 2;
        }
        if let Some(edges) = &segments {
            let longest = edges.iter().map(|e| e.len).fold(0., f64::max);
            while side > 4 && longest * side as f64 > 0.2 * extent {
                side /= 2;
            }
            if longest * side as f64 > 0.2 * extent || longest * m.k > 2. {
                return Err("refine the boundary mesh");
            }
        }
        let width = extent / side as f64;
        let mut bins = vec![Vec::new(); side * side];
        for (j, p) in points.iter().enumerate() {
            let index = |x: f64| ((x / width) as usize).min(side - 1);
            bins[index(p[0]) + side * index(p[1])].push(j);
        }
        let mut levels = Vec::new();
        let mut d = if m.eta.is_some() { 2 } else { 4 };
        while d <= side {
            let level = Level::new(
                m,
                d,
                extent / d as f64,
                (-tol.log10()).ceil() as usize,
                levels.last(),
                fixed,
            )?;
            levels.push(level);
            d *= 2;
        }
        let rule = UnitGaussLegendre::new(20).map_err(|_| "Gauss rule unavailable")?;
        Ok(Self {
            medium: m,
            points,
            segments,
            bins,
            rule,
            levels: RefCell::new(levels),
        })
    }

    fn project(&self, l: &mut Level, input: &[C]) -> Result<(), &'static str> {
        let n = l.scale.len();
        let mut temp = [ZERO; 763];
        let k = self.medium.k;
        for (id, bin) in self.bins.iter().enumerate() {
            if bin.is_empty() {
                continue;
            }
            l.active[id] = true;
            let c = l.center(id);
            let moments = &mut l.up[id * n..(id + 1) * n];
            for &j in bin {
                let q = Z::new(input[j].re, input[j].im);
                if let Some(edges) = &self.segments {
                    let [a, b] = edges[j].normal;
                    for (y, w) in edges[j].nodes(&self.rule) {
                        basis(k, [c[0] - y[0], c[1] - y[1]], &mut temp[..n + 2])?;
                        for i in 0..n {
                            // Derivative in source coordinates is minus the
                            // derivative in center-minus-source coordinates.
                            let d = (temp[i + 2] - temp[i]) * a - I * b * (temp[i] + temp[i + 2]);
                            moments[i] += q * (d * 0.5 - I * temp[i + 1]) * (k * w * l.scale[i]);
                        }
                    }
                } else {
                    let y = self.points[j];
                    basis(k, [c[0] - y[0], c[1] - y[1]], &mut temp[..n])?;
                    for i in 0..n {
                        moments[i] += q * temp[i] * l.scale[i];
                    }
                }
            }
        }
        Ok(())
    }
    fn evaluate(&self, l: &Level, input: &[C], output: &mut [C]) -> Result<(), &'static str> {
        let n = l.scale.len();
        let mut temp = [ZERO; 761];
        let m = self.medium;
        let side = l.side;
        for (id, bin) in self.bins.iter().enumerate() {
            if bin.is_empty() {
                continue;
            }
            let c = l.center(id);
            let a = id % side;
            let b = id / side;
            for &i in bin {
                let x = self.points[i];
                basis(m.k, [x[0] - c[0], x[1] - c[1]], &mut temp[..n])?;
                let mut sum = ZERO;
                for j in 0..n {
                    sum += l.local[id * n + j] * temp[j] * l.scale[j];
                }
                for sy in b.saturating_sub(1)..=(b + 1).min(side - 1) {
                    let image = m.eta.is_some() && b == 0 && sy == 0;
                    for sx in a.saturating_sub(1)..=(a + 1).min(side - 1) {
                        for &j in &self.bins[sy * side + sx] {
                            let y = self.points[j];
                            let dx = x[0] - y[0];
                            let mut v = if let Some(edges) = &self.segments {
                                edges[j].integrate(x, m, false, &self.rule)?
                            } else if i == j {
                                ZERO
                            } else {
                                free(m.k * (dx * dx + (x[1] - y[1]).powi(2)).sqrt())
                            };
                            if image {
                                v += if let Some(edges) = &self.segments {
                                    edges[j].integrate(x, m, true, &self.rule)?
                                } else {
                                    m.reaction(dx, x[1] + y[1], 0)?
                                };
                            }
                            sum += Z::new(input[j].re, input[j].im) * v;
                        }
                    }
                }
                if !sum.is_finite() {
                    return Err("invalid potential or duplicate point");
                }
                output[i] = C::new(sum.re, sum.im);
            }
        }
        Ok(())
    }
}
impl ComplexLinearOperator for Wideband {
    fn dimension(&self) -> usize {
        self.points.len()
    }
    fn apply(&self, input: &[C], output: &mut [C]) -> Result<(), Error> {
        if input.len() != self.dimension() || output.len() != self.dimension() {
            return Err(Error::InvalidShape);
        }
        let mut levels = self
            .levels
            .try_borrow_mut()
            .map_err(|_| Error::OperatorFailure)?;
        let leaf = levels.len() - 1;
        for l in &mut *levels {
            l.up.fill(ZERO);
            l.local.fill(ZERO);
        }
        self.project(&mut levels[leaf], input)
            .map_err(|_| Error::OperatorFailure)?;
        for i in (1..=leaf).rev() {
            let (pa, ch) = levels.split_at_mut(i);
            ch[0].shift(&mut pa[i - 1], true);
        }
        for i in 0..=leaf {
            let (pa, ch) = levels.split_at_mut(i);
            if i > 0 {
                ch[0].shift(&mut pa[i - 1], false);
            }
            ch[0].translate(false);
            if self.medium.eta.is_some() {
                ch[0].translate(true);
            }
        }
        self.evaluate(&levels[leaf], input, output)
            .map_err(|_| Error::OperatorFailure)
    }
}
