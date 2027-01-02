//! Canonical source in Atlas tools/xtask-policy/src. Update there and copy verbatim.

pub(super) const BURN_MANIFEST_DEPS: &[&str] = &["burn", "burn-ndarray"];

const BURN_SOURCE_TOKENS: &[&str] = &[
    "burn::",
    "burn_ndarray",
    "AutodiffBackend",
    "GradientsParams",
    "TensorData",
    "Shape::new",
    "Param<",
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "BurnPINN",
    "BurnWave",
    "burn_wave_equation",
];

pub(super) fn burn_source_reference_count(text: &str) -> usize {
    BURN_SOURCE_TOKENS
        .iter()
        .map(|token| text.matches(token).count())
        .sum()
}
