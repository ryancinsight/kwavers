//! Octree data structure for 3D adaptive mesh refinement

use kwavers_core::error::KwaversResult;
use kwavers_grid::Bounds;
use leto::Array3;

/// Octree node for spatial subdivision
#[derive(Debug, Clone)]
pub struct OctreeNode {
    /// Node bounds
    pub bounds: Bounds,
    /// Refinement level (0 = root)
    pub level: usize,
    /// Node data
    pub data: NodeData,
    /// Child nodes (8 for octree)
    pub children: Option<Box<[Self; 8]>>,
}

/// Node data stored at each octree node
#[derive(Debug, Clone)]
pub enum NodeData {
    /// Leaf node with field values
    Leaf(Vec<f64>),
    /// Internal node (no data)
    Internal,
}

impl OctreeNode {
    /// Create a new octree node
    #[must_use]
    pub fn new(bounds: Bounds, level: usize) -> Self {
        Self {
            bounds,
            level,
            data: NodeData::Leaf(Vec::new()),
            children: None,
        }
    }

    /// Check if node is a leaf
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.children.is_none()
    }

    /// Refine this node by creating children
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn refine(&mut self) -> KwaversResult<()> {
        if self.children.is_some() {
            return Ok(()); // Already refined
        }

        let children = self.create_children()?;
        self.children = Some(Box::new(children));
        self.data = NodeData::Internal;

        Ok(())
    }

    /// Create child nodes
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn create_children(&self) -> KwaversResult<[Self; 8]> {
        let mid = self.bounds.center();
        let min = self.bounds.min;
        let max = self.bounds.max;

        Ok([
            // Bottom layer (z = min)
            Self::new(
                Bounds::new([min[0], min[1], min[2]], [mid[0], mid[1], mid[2]]),
                self.level + 1,
            ),
            Self::new(
                Bounds::new([mid[0], min[1], min[2]], [max[0], mid[1], mid[2]]),
                self.level + 1,
            ),
            Self::new(
                Bounds::new([min[0], mid[1], min[2]], [mid[0], max[1], mid[2]]),
                self.level + 1,
            ),
            Self::new(
                Bounds::new([mid[0], mid[1], min[2]], [max[0], max[1], mid[2]]),
                self.level + 1,
            ),
            // Top layer (z = mid)
            Self::new(
                Bounds::new([min[0], min[1], mid[2]], [mid[0], mid[1], max[2]]),
                self.level + 1,
            ),
            Self::new(
                Bounds::new([mid[0], min[1], mid[2]], [max[0], mid[1], max[2]]),
                self.level + 1,
            ),
            Self::new(
                Bounds::new([min[0], mid[1], mid[2]], [mid[0], max[1], max[2]]),
                self.level + 1,
            ),
            Self::new(
                Bounds::new([mid[0], mid[1], mid[2]], [max[0], max[1], max[2]]),
                self.level + 1,
            ),
        ])
    }

    /// Coarsen by removing children
    pub fn coarsen(&mut self) {
        self.children = None;
        self.data = NodeData::Leaf(Vec::new());
    }
}

/// Octree structure for adaptive mesh refinement
#[derive(Debug)]
pub struct Octree {
    /// Root node
    root: OctreeNode,
    /// Maximum refinement level
    max_level: usize,
}

impl Octree {
    /// Create a new octree
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(bounds: Bounds, max_level: usize) -> KwaversResult<Self> {
        Ok(Self {
            root: OctreeNode::new(bounds, 0),
            max_level,
        })
    }

    /// Get the bounds of the octree
    #[must_use]
    pub fn bounds(&self) -> &Bounds {
        &self.root.bounds
    }

    /// Get a reference to the root node
    #[must_use]
    pub fn root(&self) -> &OctreeNode {
        &self.root
    }

    /// Update refinement based on markers
    ///
    /// `markers` is a cell lattice spanning the root bounds: 1 = refine,
    /// -1 = coarsen, 0 = no change.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn update_refinement(&mut self, markers: &Array3<i8>) -> KwaversResult<()> {
        let domain = self.root.bounds;
        Self::update_node(&mut self.root, &domain, markers, self.max_level)
    }

    fn update_node(
        node: &mut OctreeNode,
        domain: &Bounds,
        markers: &Array3<i8>,
        max_level: usize,
    ) -> KwaversResult<()> {
        let should_refine = Self::check_refinement_marker(node, domain, markers);

        if should_refine && node.level < max_level {
            node.refine()?;
        } else if Self::check_coarsening(node, domain, markers) {
            node.coarsen();
        }

        if let Some(ref mut children) = node.children {
            for child in children.iter_mut() {
                Self::update_node(child, domain, markers, max_level)?;
            }
        }

        Ok(())
    }

    /// Marker cells covered by `node`, mapped onto the marker lattice
    /// relative to the root `domain` ([`Bounds::cell_index_ranges`],
    /// kwavers#1410). `None` when the domain is degenerate or the node
    /// covers no cell.
    fn covered_markers<'a>(
        node: &OctreeNode,
        domain: &Bounds,
        markers: &'a Array3<i8>,
    ) -> Option<impl Iterator<Item = i8> + 'a> {
        let [xs, ys, zs] = domain.cell_index_ranges(&node.bounds, markers.shape())?;
        if xs.is_empty() || ys.is_empty() || zs.is_empty() {
            return None;
        }
        Some(xs.flat_map(move |i| {
            let zs = zs.clone();
            ys.clone()
                .flat_map(move |j| zs.clone().map(move |k| markers[[i, j, k]]))
        }))
    }

    /// Check if node should be refined based on marker array
    ///
    /// A node is marked for refinement if any marker cell its bounds touch
    /// is positive (1 = refine); a degenerate domain marks nothing.
    ///
    /// References:
    /// - Berger & Oliger (1984): "Adaptive mesh refinement for hyperbolic PDEs"
    /// - Lohner (1987): "Adaptive remeshing for transient problems"
    fn check_refinement_marker(node: &OctreeNode, domain: &Bounds, markers: &Array3<i8>) -> bool {
        Self::covered_markers(node, domain, markers).is_some_and(|mut m| m.any(|v| v > 0))
    }

    /// Check if an internal node can be coarsened based on marker array
    ///
    /// A node is coarsened only when all of its children are leaves and
    /// *every* marker cell its bounds touch is negative (-1 = coarsen).
    /// A 0 marker means "no change" (the hysteresis band of
    /// `RefinementManager::mark_cells`), so it keeps an existing refinement
    /// instead of coarsening it; a node that covers no cell is kept.
    ///
    /// References:
    /// - Berger & Colella (1989): "Local adaptive mesh refinement for shock hydrodynamics"
    /// - Bangerth, Hartmann & Kanschat (2007), deal.II: a cell is coarsened
    ///   only if all its children carry the coarsen flag
    /// - Burstedde, Wilcox & Ghattas (2011), p4est: `p4est_coarsen` decides
    ///   per family of children, never from one child alone
    fn check_coarsening(node: &OctreeNode, domain: &Bounds, markers: &Array3<i8>) -> bool {
        node.children.as_ref().is_some_and(|children| {
            children.iter().all(OctreeNode::is_leaf)
                && Self::covered_markers(node, domain, markers)
                    .is_some_and(|mut m| m.all(|v| v < 0))
        })
    }

    /// Count total nodes
    #[must_use]
    pub fn node_count(&self) -> usize {
        Self::count_nodes(&self.root)
    }

    fn count_nodes(node: &OctreeNode) -> usize {
        Self::count_nodes_recursive(node)
    }

    fn count_nodes_recursive(node: &OctreeNode) -> usize {
        let mut count = 1;
        if let Some(ref children) = node.children {
            for child in children.iter() {
                count += Self::count_nodes_recursive(child);
            }
        }
        count
    }

    /// Count leaf nodes
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        Self::count_leaves(&self.root)
    }

    fn count_leaves(node: &OctreeNode) -> usize {
        Self::count_leaves_recursive(node)
    }

    fn count_leaves_recursive(node: &OctreeNode) -> usize {
        if node.is_leaf() {
            1
        } else if let Some(ref children) = node.children {
            children.iter().map(Self::count_leaves_recursive).sum()
        } else {
            0
        }
    }

    /// Estimate memory usage
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        self.node_count() * std::mem::size_of::<OctreeNode>()
    }
}
