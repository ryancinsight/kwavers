use super::super::singular::UnitGaussLegendre;
use super::spectral::{checked, free, Medium, Point, I, Z, ZERO};

/// Value and Cartesian gradients at the target and source, respectively.
#[derive(Debug, Clone, Copy)]
pub struct Jet {
    /// Outgoing potential.
    pub value: Z,
    /// Dot with the observation normal to form the target derivative.
    pub target: [Z; 2],
    /// Dot with the obstacle normal to form the double layer.
    pub source: [Z; 2],
}

impl Medium {
    /// Evaluate a distinct pair. Plane traces use the downward normal.
    ///
    /// # Errors
    /// Rejects coincident points, invalid ground geometry and nonfinite potentials.
    pub fn green(self, x: Point, y: Point) -> Result<Jet, &'static str> {
        let [a, b] = [x[0] - y[0], x[1] - y[1]];
        let r = a.hypot(b);
        if !(r > 0. && r.is_finite()) || (self.eta.is_some() && (x[1] < 0. || y[1] < 0.)) {
            return Err("invalid or coincident pair");
        }
        let z = self.k * r;
        let d = Z::new(libm::y1(z), -libm::j1(z)) * (0.25 * self.k / r);
        let mut jet = Jet {
            value: checked(free(z))?,
            target: [checked(a * d)?, checked(b * d)?],
            source: [-a * d, -b * d],
        };
        if self.eta.is_some() {
            let t = self.reflected(a, x[1] + y[1])?;
            jet.value += t.value;
            for j in 0..2 {
                jet.target[j] += t.target[j];
                jet.source[j] += t.source[j];
            }
        }
        Ok(jet)
    }
    pub(super) fn reflected(self, x: f64, h: f64) -> Result<Jet, &'static str> {
        let mut v = [ZERO; 3];
        self.orders(x, h, &mut v)?;
        let dx = checked((v[2] - v[0]) * (self.k * 0.5))?;
        let dz = checked((v[2] + v[0]) * (self.k * 0.5) * I)?;
        Ok(Jet {
            value: v[1],
            target: [dx, dz],
            source: [-dx, dz],
        })
    }
}

/// Directed edge. For a counterclockwise obstacle the exterior normal points right.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub(super) mid: Point,
    pub(super) normal: Point,
    pub(super) len: f64,
}
impl Segment {
    /// Construct a nondegenerate edge entirely above the interface.
    ///
    /// # Errors
    /// Rejects zero length, nonfinite endpoints and edges touching or crossing the ground.
    pub fn new(a: Point, b: Point) -> Result<Self, &'static str> {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if !(len > 0. && len.is_finite() && a[1] > 0. && b[1] > 0.) {
            return Err("invalid segment");
        }
        Ok(Self {
            mid: [a[0] + dx * 0.5, a[1] + dy * 0.5],
            len,
            normal: [dy / len, -dx / len],
        })
    }
    /// Point at which the boundary equation is enforced.
    pub fn midpoint(self) -> Point {
        self.mid
    }
    pub(super) fn nodes(self, rule: &UnitGaussLegendre) -> impl Iterator<Item = (Point, f64)> + '_ {
        rule.points.iter().map(move |&(u, w)| {
            let t = (u - 0.5) * self.len;
            (
                [
                    self.mid[0] - t * self.normal[1],
                    self.mid[1] + t * self.normal[0],
                ],
                w * self.len,
            )
        })
    }
    /// Midpoint collocation of 1/2 + D - ik S. Supply the same edge for the
    /// principal value. Refine the mesh to resolve near touches and wavelengths.
    ///
    /// # Errors
    /// Returns an error for invalid quadrature or an unrepresentable kernel.
    pub fn entry(self, medium: Medium, source: Self) -> Result<Z, &'static str> {
        let rule = UnitGaussLegendre::new(20).map_err(|_| "Gauss rule unavailable")?;
        let mut value = source.integrate(self.mid, medium, false, &rule)?;
        if medium.eta.is_some() {
            value += source.integrate(self.mid, medium, true, &rule)?;
        }
        checked(value)
    }
    pub(super) fn integrate(
        self,
        x: Point,
        m: Medium,
        image: bool,
        rule: &UnitGaussLegendre,
    ) -> Result<Z, &'static str> {
        if !image && x == self.mid {
            // A straight panel's free double layer has zero principal value.
            // Integrate both logarithmic halves with r=(length/2)t^6.
            let mut s = ZERO;
            for &(t, w) in &rule.points {
                s += free(m.k * self.len * 0.5 * t.powi(6)) * (6. * self.len * t.powi(5) * w);
            }
            return checked(0.5 - I * m.k * s);
        }
        let mut sum = ZERO;
        for (y, w) in self.nodes(rule) {
            let g = if image {
                m.reflected(x[0] - y[0], x[1] + y[1])?
            } else {
                Medium { k: m.k, eta: None }.green(x, y)?
            };
            sum += w
                * (g.source[0] * self.normal[0] + g.source[1] * self.normal[1] - I * m.k * g.value);
        }
        checked(sum)
    }
}
