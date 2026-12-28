//! Temporary bridge until the typed Electra board API ships on crates.io.

fn main() {
    println!("cargo::rerun-if-changed=Cargo.toml");
    println!("cargo::rustc-check-cfg=cfg(electra_typed_distances)");
    // Cargo removes Git sources when packaging. The current registry floor
    // (board 0.10.1) still exposes the two millimetre fields as f64.
    if include_str!("Cargo.toml").contains("https://github.com/ryancinsight/electra") {
        println!("cargo::rustc-cfg=electra_typed_distances");
    }
}
