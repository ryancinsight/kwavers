//! Lowering a [`PhasedArray`] to the solver's [`GridSource`].
//!
//! This module owns the two conventions that every campaign harness
//! previously re-implemented by hand (kwavers #1702):
//!
//! 1. **Point ordering.** The solver's source handler enumerates mask
//!    points in Fortran order — `k` outer, then `j`, then `i` — and reads
//!    `u_signal` / `p_signal` slots in that order. A signal array filled
//!    in any other order silently drives the wrong elements. Lowering
//!    emits slots in exactly the solver's enumeration order, so callers
//!    never see the convention.
//! 2. **Dense signal materialisation.** `GridSource` carries a fully
//!    materialised `(3, n_points, n_steps)` velocity signal. Lowering
//!    samples the shared [`super::DriveWaveform`] per element with that
//!    element's total phase, apodisation and directivity weight, split
//!    along the element normal.
//!
//! Elements are snapped to their nearest grid cell. If several elements
//! snap to the same cell their signals are summed into the shared slot
//! (physical superposition) and the mask value stays 1.0. An element
//! outside the grid is an error, never a silent drop.

use super::{Directivity, PhasedArray};
use crate::GridSource;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid;
use leto::{Array2, Array3};

fn validation(message: String) -> KwaversError {
    KwaversError::Validation(ValidationError::ConstraintViolation { message })
}

/// One lowered slot: an occupied grid cell and the indices of the
/// elements snapped to it (more than one when elements share a cell).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArraySlot {
    /// Occupied grid cell `(i, j, k)`.
    pub cell: (usize, usize, usize),
    /// Indices of the elements lowered into this cell, in element order.
    pub elements: Vec<usize>,
}

impl PhasedArray {
    /// Lower to a velocity [`GridSource`]: `u_mask` with 1.0 at every
    /// element cell and `u_signal[c, slot, n]` the per-element drive
    /// split along element normals, in the solver's point order.
    ///
    /// `dt` is the solver timestep \[s\] and `nt` the number of signal
    /// samples to materialise; sample `n` is taken at `t = n * dt`,
    /// matching the campaigns' convention.
    ///
    /// # Errors
    /// Returns a validation error if the array is empty, `dt` or `nt` is
    /// not positive, the waveform frequency is not positive, or an element
    /// lies outside the grid.
    pub fn to_grid_source(&self, grid: &Grid, dt: f64, nt: usize) -> KwaversResult<GridSource> {
        let slots = self.slots_validated(grid, dt, nt)?;
        let mut mask = Array3::<f64>::zeros((grid.nx, grid.ny, grid.nz));
        let mut signal = Array3::<f64>::zeros((3, slots.len(), nt));
        for (slot, ArraySlot { cell, elements }) in slots.iter().enumerate() {
            mask[[cell.0, cell.1, cell.2]] = 1.0;
            for &element in elements {
                let phase = self.element_phase(element);
                let amp = self.effective_amplitude(element);
                let normal = self.elements[element].normal;
                for n in 0..nt {
                    let s = amp * self.waveform.sample(n as f64 * dt, phase);
                    for c in 0..3 {
                        signal[[c, slot, n]] += normal[c] * s;
                    }
                }
            }
        }
        Ok(GridSource {
            u_mask: Some(mask),
            u_signal: Some(signal),
            u_mode: self.mode,
            ..GridSource::new_empty()
        })
    }

    /// Lower to a pressure [`GridSource`]: `p_mask` with 1.0 at every
    /// element cell and `p_signal[slot, n]` the per-element drive
    /// (directionless; element normals are ignored).
    ///
    /// # Errors
    /// Same conditions as [`PhasedArray::to_grid_source`].
    pub fn to_pressure_grid_source(
        &self,
        grid: &Grid,
        dt: f64,
        nt: usize,
    ) -> KwaversResult<GridSource> {
        let slots = self.slots_validated(grid, dt, nt)?;
        let mut mask = Array3::<f64>::zeros((grid.nx, grid.ny, grid.nz));
        let mut signal = Array2::<f64>::zeros((slots.len(), nt));
        for (slot, ArraySlot { cell, elements }) in slots.iter().enumerate() {
            mask[[cell.0, cell.1, cell.2]] = 1.0;
            for &element in elements {
                let phase = self.element_phase(element);
                let amp = self.effective_amplitude(element);
                for n in 0..nt {
                    signal[[slot, n]] += amp * self.waveform.sample(n as f64 * dt, phase);
                }
            }
        }
        Ok(GridSource {
            p_mask: Some(mask),
            p_signal: Some(signal),
            p_mode: self.mode,
            ..GridSource::new_empty()
        })
    }

    /// The cells this array occupies on `grid`, in the solver's Fortran
    /// point order, each with the indices of the elements lowered into
    /// it. Exposed for inspection and for testing the point-ordering
    /// convention.
    ///
    /// # Errors
    /// Returns a validation error if the array is empty or an element
    /// lies outside the grid.
    pub fn slots(&self, grid: &Grid) -> KwaversResult<Vec<ArraySlot>> {
        self.compute_slots(grid)
    }

    /// Validate the lowering inputs and compute the slots in the solver's
    /// Fortran point order (`k` outer, `j`, then `i`).
    fn slots_validated(&self, grid: &Grid, dt: f64, nt: usize) -> KwaversResult<Vec<ArraySlot>> {
        if let Directivity::Piston { ka } = self.directivity {
            if !ka.is_finite() || ka < 0.0 {
                return Err(validation(format!(
                    "piston ka must be finite and nonnegative, got {ka}"
                )));
            }
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err(validation(format!(
                "timestep dt must be positive and finite, got {dt}"
            )));
        }
        if nt == 0 {
            return Err(validation("signal length nt must be at least 1".to_owned()));
        }
        if !(self.waveform.frequency().is_finite() && self.waveform.frequency() > 0.0) {
            return Err(validation(format!(
                "waveform frequency must be positive and finite, got {}",
                self.waveform.frequency()
            )));
        }
        self.compute_slots(grid)
    }

    fn compute_slots(&self, grid: &Grid) -> KwaversResult<Vec<ArraySlot>> {
        if self.elements.is_empty() {
            return Err(validation(
                "phased array has no elements to lower".to_owned(),
            ));
        }
        let mut map: std::collections::HashMap<(usize, usize, usize), Vec<usize>> =
            std::collections::HashMap::new();
        for (index, element) in self.elements.iter().enumerate() {
            let cell = snap(grid, element.position).ok_or_else(|| {
                validation(format!(
                    "element {index} at {:?} m lies outside the grid (origin {:?}, size {}x{}x{}, spacing ({}, {}, {}))",
                    element.position,
                    grid.origin,
                    grid.nx,
                    grid.ny,
                    grid.nz,
                    grid.dx,
                    grid.dy,
                    grid.dz
                ))
            })?;
            map.entry(cell).or_default().push(index);
        }
        let mut slots: Vec<ArraySlot> = map
            .into_iter()
            .map(|(cell, elements)| ArraySlot { cell, elements })
            .collect();
        slots.sort_by_key(|slot| (slot.cell.2, slot.cell.1, slot.cell.0));
        Ok(slots)
    }
}

/// Snap a physical position \[m\] to its nearest grid cell.
///
/// Uses rounding (nearest node), not the floor of
/// [`Grid::position_to_indices`]: a source placed at a physical point
/// belongs to its nearest node. Positions constructed as
/// `origin + index * spacing` round-trip exactly.
fn snap(grid: &Grid, position: [f64; 3]) -> Option<(usize, usize, usize)> {
    let i = snap_axis(position[0], grid.origin[0], grid.dx, grid.nx)?;
    let j = snap_axis(position[1], grid.origin[1], grid.dy, grid.ny)?;
    let k = snap_axis(position[2], grid.origin[2], grid.dz, grid.nz)?;
    Some((i, j, k))
}

fn snap_axis(x: f64, origin: f64, spacing: f64, count: usize) -> Option<usize> {
    if !x.is_finite() {
        return None;
    }
    let idx = ((x - origin) / spacing).round();
    if idx < 0.0 || idx >= count as f64 {
        return None;
    }
    Some(idx as usize)
}
