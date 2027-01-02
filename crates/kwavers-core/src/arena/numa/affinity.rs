use themis::NumaNodeId;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use themis::{bind_current_thread_to, current_thread_affinity, ThreadAffinity as Target};

use crate::error::KwaversResult;
#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::{arena::numa::detect_topology, error::KwaversError};

/// Thread affinity configuration.
#[derive(Debug, Clone)]
pub struct ThreadAffinity {
    pub node: Option<NumaNodeId>,
    pub cpus: Option<Vec<usize>>,
    pub respect_existing: bool,
}

impl ThreadAffinity {
    #[must_use]
    pub fn for_node(node: NumaNodeId) -> Self {
        Self {
            node: Some(node),
            cpus: None,
            respect_existing: false,
        }
    }

    #[must_use]
    pub fn for_cpus(cpus: Vec<usize>) -> Self {
        Self {
            node: None,
            cpus: Some(cpus),
            respect_existing: false,
        }
    }

    /// Unrestricted.
    #[must_use]
    pub fn unrestricted() -> Self {
        Self {
            node: None,
            cpus: None,
            respect_existing: true,
        }
    }
}

/// Apply a validated mask through Themis. An unrestricted request with
/// respect_existing set leaves the existing mask intact. Explicit requests
/// with that flag are intersected with the current mask. As before, a node
/// takes precedence over a CPU list and unsupported platforms do nothing.
///
/// # Errors
/// Rejects absent nodes, empty or unrepresentable masks and OS failures.
pub fn set_thread_affinity(affinity: &ThreadAffinity) -> KwaversResult<()> {
    set_current_thread_affinity(affinity)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn rejected(error: impl std::fmt::Display) -> KwaversError {
    KwaversError::System(crate::error::SystemError::ResourceUnavailable {
        resource: format!("CPU affinity: {error}"),
    })
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn target(cpus: impl Iterator<Item = usize> + Clone, respect: bool) -> KwaversResult<Target> {
    #[cfg(target_os = "linux")]
    const LIMIT: usize = libc::CPU_SETSIZE as usize;
    #[cfg(target_os = "windows")]
    const LIMIT: usize = usize::BITS as usize;
    // Validate every id before narrowing or filtering. Retain the public
    // single-mask bound even when Themis supports a wider native mask.
    if cpus.clone().any(|id| id >= LIMIT) {
        return Err(rejected("processor outside mask"));
    }
    let existing = respect
        .then(current_thread_affinity)
        .transpose()
        .map_err(rejected)?;
    let ids = cpus
        .filter_map(|id| u32::try_from(id).ok())
        .filter(|&id| existing.as_ref().is_none_or(|mask| mask.contains(id)));
    Target::from_processors(ids).map_err(rejected)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn set_current_thread_affinity(affinity: &ThreadAffinity) -> KwaversResult<()> {
    let mask = if let Some(node) = affinity.node {
        let topology = detect_topology();
        let info = topology
            .node_index(node)
            .and_then(|i| topology.numa_nodes().get(i))
            .ok_or_else(|| rejected("unknown NUMA node"))?;
        target(
            info.processors.iter().map(|&id| id as usize),
            affinity.respect_existing,
        )?
    } else if let Some(cpus) = &affinity.cpus {
        target(cpus.iter().copied(), affinity.respect_existing)?
    } else if affinity.respect_existing {
        return Ok(());
    } else {
        let topology = detect_topology();
        target(
            topology
                .numa_nodes()
                .iter()
                .flat_map(|n| n.processors.iter().map(|&id| id as usize)),
            false,
        )?
    };
    bind_current_thread_to(&mask).map(|_| ()).map_err(rejected)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn set_current_thread_affinity(_affinity: &ThreadAffinity) -> KwaversResult<()> {
    Ok(())
}
