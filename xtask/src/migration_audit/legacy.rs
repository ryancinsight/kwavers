//! Canonical source in Atlas tools/xtask-policy/src. Update there and copy verbatim.

pub(super) const LEGACY_MANIFEST_DEPS: &[&str] = &[
    "nalgebra",
    "nalgebra-sparse",
    "ndarray",
    "burn",
    "burn-ndarray",
    "tokio",
    "rayon",
    "approx",
    "num-traits",
    "rustfft",
];

const LEGACY_SOURCE_TOKENS: &[&str] = &[
    "nalgebra::",
    "ndarray::",
    "burn::",
    "burn_ndarray",
    "tokio::",
    "rayon::",
    "approx::",
    "num_traits::",
    "rustfft::",
];

pub(super) const ATLAS_MANIFEST_DEPS: &[&str] = &["moirai", "leto", "hephaestus", "coeus"];

pub(super) fn has_any_manifest_dep(text: &str, deps: &[&str]) -> bool {
    text.lines().any(|line| {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('[') {
            return false;
        }

        let Some((raw_key, _)) = trimmed.split_once('=') else {
            return false;
        };

        let key = raw_key.trim();
        deps.contains(&key.strip_suffix(".workspace").unwrap_or(key))
    })
}

pub(super) fn legacy_source_reference_count<const EXCLUDE_NUMPY: bool>(text: &str) -> usize {
    LEGACY_SOURCE_TOKENS
        .iter()
        .map(|token| {
            text.match_indices(token)
                // NumPy's PyO3 facade re-exports ndarray types. It is an FFI
                // boundary, not a direct legacy-compute dependency.
                .filter(|(offset, _)| {
                    !EXCLUDE_NUMPY || *token != "ndarray::" || !text[..*offset].ends_with("numpy::")
                })
                .count()
        })
        .sum()
}
