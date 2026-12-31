//! Two-dimensional outgoing Helmholtz potentials, exp(-i omega t).
//! Coordinates are in one common length unit. Both k and eta are inverse lengths.
//! See Xia et al., arXiv:2612.46469v1, equations (2), (24), (29)–(31).
mod images;
mod spectral;
pub use spectral::{Medium, Point};
mod panel;
pub use panel::{Jet, Segment};
mod operator;
mod translation;
pub use operator::Wideband;
