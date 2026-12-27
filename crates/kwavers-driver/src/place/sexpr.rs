//! Minimal KiCad S-expression parser kernel, delegating to [`electra_board::kicad::sexpr`].

#[cfg(any(feature = "io", test))]
pub(crate) use electra_board::kicad::sexpr::Sexpr;

#[cfg(test)]
pub(crate) use electra_board::kicad::sexpr::{child, xyz_child};

/// Tokenise and parse one top-level S-expression, mapping parse offsets to [`crate::Error`].
#[cfg(any(feature = "io", test))]
pub(crate) fn parse_sexpr(src: &str) -> crate::Result<Sexpr> {
    electra_board::kicad::sexpr::parse_sexpr(src)
        .map_err(|err| crate::error::manifest::parse_err(err.offset, err.message))
}
