//! `Arc<dyn Source>` → `Box<dyn Source>` bridge.
//!
//! The controller stores sources as `Arc<dyn Source>` (shared, cheap to
//! clone into builders and statistics), while the solver trait
//! ([`kwavers_solver::interface::Solver::add_source`]) consumes
//! `Box<dyn Source>`. An `Arc` cannot be moved into a `Box` when other
//! references exist, so this adapter wraps the `Arc` and forwards every
//! [`Source`] method to it — the same delegation pattern as the
//! `ArcSourceAdapter` local to the Westervelt FDTD plugin in
//! `kwavers-solver`, which is private to that crate and cannot be reused
//! from here.

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_signal::Signal;
use kwavers_source::types::SourceFocalProperties;
use kwavers_source::{Source, SourceField, TemporalChannel};
use leto::Array3;
use std::sync::Arc;

/// Forwarding wrapper that lets an `Arc<dyn Source>` be handed to a solver
/// as a `Box<dyn Source>` without giving up the controller's shared handle.
#[derive(Debug)]
pub(crate) struct ArcSourceAdapter {
    inner: Arc<dyn Source>,
}

impl ArcSourceAdapter {
    pub(crate) fn new(inner: Arc<dyn Source>) -> Self {
        Self { inner }
    }
}

impl Source for ArcSourceAdapter {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        self.inner.create_mask(grid)
    }

    fn add_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        self.inner.add_mask_into(grid, mask);
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        self.inner.create_mask_into(grid, mask);
    }

    fn amplitude(&self, t: f64) -> f64 {
        self.inner.amplitude(t)
    }

    fn temporal_channels(&self, grid: &Grid) -> KwaversResult<Option<Vec<TemporalChannel>>> {
        self.inner.temporal_channels(grid)
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        self.inner.positions()
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        self.inner.for_each_position(visitor);
    }

    fn signal(&self) -> &dyn Signal {
        self.inner.signal()
    }

    fn source_type(&self) -> SourceField {
        self.inner.source_type()
    }

    fn initial_amplitude(&self) -> f64 {
        self.inner.initial_amplitude()
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, grid: &Grid) -> f64 {
        self.inner.get_source_term(t, x, y, z, grid)
    }

    fn focal_point(&self) -> Option<(f64, f64, f64)> {
        self.inner.focal_point()
    }

    fn focal_depth(&self) -> Option<f64> {
        self.inner.focal_depth()
    }

    fn spot_size(&self) -> Option<f64> {
        self.inner.spot_size()
    }

    fn f_number(&self) -> Option<f64> {
        self.inner.f_number()
    }

    fn rayleigh_range(&self) -> Option<f64> {
        self.inner.rayleigh_range()
    }

    fn numerical_aperture(&self) -> Option<f64> {
        self.inner.numerical_aperture()
    }

    fn focal_gain(&self) -> Option<f64> {
        self.inner.focal_gain()
    }

    fn get_focal_properties(&self) -> Option<SourceFocalProperties> {
        self.inner.get_focal_properties()
    }
}
