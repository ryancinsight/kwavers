//! The FWI prior graphs, built once per inversion and reused by every
//! gradient evaluation (kwavers#1926 review: rebuilding them each iteration
//! cost a third to half of a kernel pass at 128³).
//!
//! A [`PriorGraphCache`] holds the kwavers-math difference graphs of one
//! grid shape, spacing and frozen mask: at most one per unit system
//! ([`RegularizationWeight::PerCell`] on unit spacing,
//! [`RegularizationWeight::Physical`] on the grid's) and stencil (the axis
//! stencil of TV and smoothness, the face diagonals of the four-direction
//! TV). Each is built on first use, from a cached sibling where one exists
//! (a rescale or an added stencil keeps the mask already applied), and the
//! whole cache is dropped when a call brings another shape, spacing or mask.

use kwavers_core::error::KwaversResult;
use kwavers_math::inverse_problems::{GridGraph, RegularizationWeight};
use leto::Array3;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The stencil a prior differentiates on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::inverse::fwi::time_domain) enum Stencil {
    /// Axis differences `e_α` (TV, smoothness).
    Axis,
    /// Axis plus face diagonals `e_a ± e_b` (four-direction TV).
    FaceDiagonals,
}

/// Graphs shared by the clones of one processor; see the module docs.
#[derive(Debug, Default)]
pub(in crate::inverse::fwi::time_domain) struct PriorGraphCache(Mutex<Option<PriorGraphs>>);

impl Clone for PriorGraphCache {
    fn clone(&self) -> Self {
        Self(Mutex::new(self.lock().clone()))
    }
}

impl PriorGraphCache {
    fn lock(&self) -> MutexGuard<'_, Option<PriorGraphs>> {
        // A panic while the lock was held cannot leave a half-built graph
        // behind (graphs are inserted only once complete), so a poisoned
        // cache is still valid.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The graph of `stencil` in the units of `weight` on a grid of `shape`,
    /// `spacing` (metres) and `frozen` voxels, building it (and resetting
    /// the cache when the grid or mask changed) on first use.
    ///
    /// # Errors
    /// Returns `Err` if a spacing is not finite and positive or `frozen`
    /// does not have `shape`.
    pub(in crate::inverse::fwi::time_domain) fn graph(
        &self,
        shape: [usize; 3],
        spacing: [f64; 3],
        frozen: Option<&Array3<bool>>,
        weight: RegularizationWeight,
        stencil: Stencil,
    ) -> KwaversResult<Arc<GridGraph<3>>> {
        let mut cache = self.lock();
        if !cache
            .as_ref()
            .is_some_and(|graphs| graphs.matches(shape, spacing, frozen))
        {
            *cache = None;
        }
        cache
            .get_or_insert_with(|| PriorGraphs::new(shape, spacing, frozen))
            .get(weight.is_physical(), stencil, frozen)
    }
}

/// The graphs of one grid shape, spacing and mask, indexed
/// `[physical][face diagonals]`.
#[derive(Debug, Clone)]
struct PriorGraphs {
    shape: [usize; 3],
    spacing: [f64; 3],
    frozen: Option<Vec<bool>>,
    graphs: [[Option<Arc<GridGraph<3>>>; 2]; 2],
}

impl PriorGraphs {
    fn new(shape: [usize; 3], spacing: [f64; 3], frozen: Option<&Array3<bool>>) -> Self {
        Self {
            shape,
            spacing,
            frozen: frozen.map(|mask| mask.iter().copied().collect()),
            graphs: Default::default(),
        }
    }

    fn matches(&self, shape: [usize; 3], spacing: [f64; 3], frozen: Option<&Array3<bool>>) -> bool {
        self.shape == shape
            && self.spacing == spacing
            && match (&self.frozen, frozen) {
                (None, None) => true,
                (Some(cached), Some(mask)) => match mask.as_slice() {
                    Some(slice) => cached.as_slice() == slice,
                    None => cached.iter().eq(mask.iter()),
                },
                _ => false,
            }
    }

    fn get(
        &mut self,
        physical: bool,
        stencil: Stencil,
        frozen: Option<&Array3<bool>>,
    ) -> KwaversResult<Arc<GridGraph<3>>> {
        let diagonal = stencil == Stencil::FaceDiagonals;
        let (p, d) = (usize::from(physical), usize::from(diagonal));
        if let Some(graph) = &self.graphs[p][d] {
            return Ok(Arc::clone(graph));
        }
        let spacing = if physical { self.spacing } else { [1.0; 3] };
        let rescale = |graph: &GridGraph<3>| graph.clone().with_spacing(spacing);
        let graph = if let Some(other_units) = &self.graphs[1 - p][d] {
            rescale(other_units)?
        } else {
            let axis = match (&self.graphs[p][0], &self.graphs[1 - p][0]) {
                (Some(same), _) => (**same).clone(),
                (None, Some(other_units)) => rescale(other_units)?,
                (None, None) => regularization_graph(self.shape, spacing, frozen)?,
            };
            if diagonal {
                axis.with_face_diagonals()?
            } else {
                axis
            }
        };
        Ok(Arc::clone(self.graphs[p][d].insert(Arc::new(graph))))
    }
}

/// The kwavers-math difference graph behind every FWI prior: the axis
/// stencil with `spacing` (metres, or unit spacing for per-cell weights),
/// minus the edges that touch a `frozen` voxel. The TV and smoothness terms
/// use it as is; the four-direction TV adds its face diagonals, scaled
/// `1/√(h_a² + h_b²)` (Zhang et al. 2023, PMC10745410).
///
/// # Errors
/// Returns `Err` if a spacing is not finite and positive or `frozen` does
/// not have the model's shape.
pub(in crate::inverse::fwi::time_domain) fn regularization_graph(
    shape: [usize; 3],
    spacing: [f64; 3],
    frozen: Option<&Array3<bool>>,
) -> KwaversResult<GridGraph<3>> {
    let graph = GridGraph::new(shape, spacing)?;
    match frozen {
        Some(mask) => graph.with_frozen_view(mask.view()),
        None => Ok(graph),
    }
}
