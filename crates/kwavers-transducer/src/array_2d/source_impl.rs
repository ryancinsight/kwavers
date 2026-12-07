//! `impl Source for TransducerArray2D`.

use super::array::TransducerArray2D;
use super::types::Array2dElement;
use aequitas::systems::si::units::{Meter, Second};
use eunomia::convert::IntegerTarget;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_signal::Signal;
use kwavers_source::{Source, TemporalChannel};
use leto::Array3;

// Sample a finite tangent rectangle once per dominant projected lattice column.
struct RasterFace {
    center: [f64; 3],
    tangent: [f64; 2],
    a: usize,
    b: usize,
    lo: isize,
    hi: isize,
    zlo: isize,
    zhi: isize,
}

impl RasterFace {
    fn new(element: &Array2dElement, grid: &Grid) -> Self {
        let center = element.position.map(|p| p.in_unit::<Meter>());
        let tangent = element.tangent_xy();
        let step = [grid.dx, grid.dy, grid.dz];
        let size = [grid.nx, grid.ny, grid.nz];
        let a = usize::from(tangent[0].abs() / step[0] < tangent[1].abs() / step[1]);
        let b = 1 - a;
        let bounds = |axis: usize, extent: f64| {
            let ic =
                isize::from_truncated(((center[axis] - grid.origin[axis]) / step[axis]).round());
            let raw_lo = isize::from_truncated(
                (((center[axis] - extent) - grid.origin[axis]) / step[axis]).ceil(),
            );
            let raw_hi = isize::from_truncated(
                (((center[axis] + extent) - grid.origin[axis]) / step[axis]).floor(),
            );
            let (lo, hi) = if raw_lo > raw_hi {
                (ic, ic)
            } else {
                (raw_lo.min(ic), raw_hi.max(ic))
            };
            (lo.max(0), hi.min(size[axis] as isize - 1))
        };
        let (lo, hi) = bounds(a, element.width.in_unit::<Meter>() / 2.0 * tangent[a].abs());
        let (zlo, zhi) = bounds(2, element.length.in_unit::<Meter>() / 2.0);
        Self {
            center,
            tangent,
            a,
            b,
            lo,
            hi,
            zlo,
            zhi,
        }
    }

    fn dependent_index(&self, i: isize, grid: &Grid) -> isize {
        let step = [grid.dx, grid.dy];
        let [a, b] = [self.a, self.b];
        let coordinate = if self.tangent[b] == 0.0 {
            self.center[b]
        } else {
            let x = grid.origin[a] + i as f64 * step[a];
            self.center[b] + (x - self.center[a]) * self.tangent[b] / self.tangent[a]
        };
        ((coordinate - grid.origin[b]) / step[b]).round() as isize
    }

    fn contains(&self, cell: [usize; 3], grid: &Grid) -> bool {
        let i = cell[self.a] as isize;
        let z = cell[2] as isize;
        i >= self.lo
            && i <= self.hi
            && z >= self.zlo
            && z <= self.zhi
            && self.dependent_index(i, grid) == cell[self.b] as isize
    }

    fn visit(&self, grid: &Grid, mut visitor: impl FnMut([usize; 3])) {
        let size = [grid.nx, grid.ny];
        for i in self.lo..=self.hi {
            let j = self.dependent_index(i, grid);
            if j < 0 || j >= size[self.b] as isize {
                continue;
            }
            for z in self.zlo..=self.zhi {
                let mut cell = [0, 0, z as usize];
                cell[self.a] = i as usize;
                cell[self.b] = j as usize;
                visitor(cell);
            }
        }
    }
}

fn grid_node(point: [f64; 3], grid: &Grid) -> Option<[usize; 3]> {
    let spacing = [grid.dx, grid.dy, grid.dz];
    let size = [grid.nx, grid.ny, grid.nz];
    let mut cell = [0; 3];
    for axis in 0..3 {
        let u = (point[axis] - grid.origin[axis]) / spacing[axis];
        let nearest = u.round();
        if !u.is_finite()
            || nearest < 0.0
            || nearest >= size[axis] as f64
            || (u - nearest).abs() > 8.0 * f64::EPSILON * u.abs().max(1.0)
        {
            return None;
        }
        cell[axis] = nearest as usize;
    }
    Some(cell)
}

// Off-grid queries use the actual finite face, including the element center.
fn point_on_face(element: &Array2dElement, point: [f64; 3]) -> bool {
    let center = element.position.map(|p| p.in_unit::<Meter>());
    if point == center {
        return true;
    }
    let [x, y, z]: [f64; 3] = std::array::from_fn(|i| point[i] - center[i]);
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return false;
    }
    let [tx, ty] = element.tangent_xy();
    let normal = (-ty).mul_add(x, tx * y);
    let along = tx.mul_add(x, ty * y);
    let tolerance = 8.0 * f64::EPSILON * x.abs().max(y.abs());
    normal.abs() <= tolerance
        && along.abs() <= element.width.in_unit::<Meter>() / 2.0
        && z.abs() <= element.length.in_unit::<Meter>() / 2.0
}

impl TransducerArray2D {
    // Also consumed by #1621 temporal-channel preparation after reconciliation.
    fn for_each_rasterized_cell(&self, grid: &Grid, visit: &mut dyn FnMut(usize, [usize; 3])) {
        for (i, element) in self.elements.iter().enumerate() {
            if !element.is_active || !self.active_elements[i] {
                continue;
            }
            RasterFace::new(element, grid).visit(grid, |cell| visit(i, cell));
        }
    }
}

impl Source for TransducerArray2D {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        let grid_ptr: *const Grid = grid;
        let grid_id = grid_ptr as u64;
        if let Some(ref cached_mask) = self.cached_mask {
            if self.cached_grid_id == Some(grid_id) {
                mask.assign(cached_mask);
                return;
            }
        }

        mask.fill(0.0);
        self.add_mask_into(grid, mask);
    }

    fn add_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        let grid_ptr: *const Grid = grid;
        let grid_id = grid_ptr as u64;
        if let Some(ref cached_mask) = self.cached_mask {
            if self.cached_grid_id == Some(grid_id) {
                for (dst, &src) in mask.iter_mut().zip(cached_mask.iter()) {
                    *dst += src;
                }
                return;
            }
        }

        self.for_each_rasterized_cell(grid, &mut |element, cell| {
            mask[cell] += self.elements[element].transmit_weight;
        });
    }

    fn temporal_channels(&self, grid: &Grid) -> KwaversResult<Option<Vec<TemporalChannel>>> {
        let mut channels: Vec<_> = self
            .elements
            .iter()
            .map(|element| TemporalChannel {
                delay: element.time_delay,
                weight: element.transmit_weight,
                cells: Vec::new(),
            })
            .collect();
        self.for_each_rasterized_cell(grid, &mut |element, cell| {
            channels[element].cells.push(cell);
        });
        channels.retain(|channel| !channel.cells.is_empty() && channel.weight != 0.0);
        for channel in &channels {
            if !channel.delay.in_unit::<Second>().is_finite() || !channel.weight.is_finite() {
                return Err(KwaversError::InvalidInput(
                    "invalid transmit channel".to_owned(),
                ));
            }
        }
        if channels
            .iter()
            .all(|channel| channel.delay.in_unit::<Second>() == 0.0)
        {
            Ok(None)
        } else {
            Ok(Some(channels))
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        match &self.signal {
            Some(signal) => signal.amplitude(t),
            None => 0.0,
        }
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        let point = [x, y, z];
        if point.iter().any(|p| !p.is_finite()) {
            return 0.0;
        }
        let node = grid_node(point, grid);
        let mut total = 0.0;
        for (i, element) in self.elements.iter().enumerate() {
            if !element.is_active || !self.active_elements[i] {
                continue;
            }
            let occupied = match node {
                Some(cell) => RasterFace::new(element, grid).contains(cell, grid),
                None => point_on_face(element, point),
            };
            if occupied {
                total += element.transmit_weight
                    * self.amplitude(t - element.time_delay.in_unit::<Second>());
            }
        }
        total
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        self.elements
            .iter()
            .enumerate()
            .filter(|(i, e)| e.is_active && self.active_elements[*i])
            .map(|(_, e)| {
                let [x, y, z] = e.position.map(|coordinate| coordinate.in_unit::<Meter>());
                (x, y, z)
            })
            .collect()
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        for (idx, element) in self.elements.iter().enumerate() {
            if element.is_active && self.active_elements[idx] {
                let [x, y, z] = element
                    .position
                    .map(|coordinate| coordinate.in_unit::<Meter>());
                visitor((x, y, z));
            }
        }
    }

    fn signal(&self) -> &dyn Signal {
        self.signal
            .as_ref()
            .expect("TransducerArray2D has no signal set; call set_signal() first")
            .as_ref()
    }
}

#[cfg(test)]
mod temporal_tests {
    use super::super::types::{ArrayCurvature, TransducerArray2DConfig};
    use super::*;
    use aequitas::systems::si::{
        quantities::{Frequency, Length, Velocity},
        units::{Hertz, MeterPerSecond},
    };

    #[test]
    fn rectangular_aperture_is_not_the_spherical_sampler() {
        let d = 2.0_f64.powi(-10);
        let m = Length::from_unit::<Meter>;
        let grid = Grid::new(16, 16, 16, d, d, d).unwrap();
        let array = TransducerArray2D::new(
            TransducerArray2DConfig {
                number_elements: 1,
                element_width: m(2.0 * d),
                element_length: m(6.0 * d),
                element_spacing: m(2.0 * d),
                curvature: ArrayCurvature::Flat,
                center_position: [m(6.0 * d); 3],
            },
            Velocity::from_unit::<MeterPerSecond>(1500.0),
            Frequency::from_unit::<Hertz>(1e6),
        )
        .unwrap();
        let mask = array.create_mask(&grid);
        assert_eq!(mask.iter().filter(|&&x| x != 0.0).count(), 21);
        assert_eq!(mask[[8, 6, 6]], 0.0);
        assert_eq!(mask[[6, 7, 6]], 0.0);
        assert_eq!(mask[[7, 6, 9]], 1.0);
        assert_eq!(mask[[6, 6, 6]], 1.0);
        assert!(array.temporal_channels(&grid).unwrap().is_none());
    }
}
