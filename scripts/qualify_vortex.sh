#!/usr/bin/env bash
# Build an isolated source consumer until Athena's new API reaches crates.io.
# Neither workspace manifest nor either workspace lockfile is edited.
set -euo pipefail
kwavers=$(cd "$(dirname "$0")/.." && pwd)
athena=$(cd "${1:?pass the Athena checkout directory}" && pwd)
consumer=$(mktemp -d)
trap 'rm -rf "$consumer"' EXIT
cp "$kwavers/Cargo.lock" "$consumer/"
cat > "$consumer/Cargo.toml" <<TOML
[package]
name = "kwavers-vortex-qualification"
version = "0.0.0"
edition = "2021"
publish = false

[[test]]
name = "vortex"
path = "$kwavers/scripts/vortex_consumer.rs"

[dependencies]
kwavers-source = { path = "$kwavers/crates/kwavers-source" }
kwavers-analysis = { path = "$kwavers/crates/kwavers-analysis" }
kwavers-math = { path = "$kwavers/crates/kwavers-math" }
athena-core = { path = "$athena/crates/athena-core" }
athena-leto = { path = "$athena/crates/athena-leto" }

[profile.test]
opt-level = 1
debug = false
TOML
git -C "$kwavers" rev-parse HEAD
git -C "$athena" rev-parse HEAD
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$kwavers/target}"
cargo metadata --format-version 1 --manifest-path "$consumer/Cargo.toml" --filter-platform x86_64-unknown-linux-gnu > /dev/null
cargo test --locked --manifest-path "$consumer/Cargo.toml" --test vortex -- --nocapture
