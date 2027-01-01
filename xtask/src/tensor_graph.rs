//! Canonical source in Atlas tools/xtask-policy/src. Update there and copy verbatim.
//! Coeus owns tensor operations. Inspect names after Cargo resolves aliases.
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::io::{BufReader, Read};
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    resolve: Resolution,
}

#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
}

#[derive(Deserialize)]
struct Resolution {
    nodes: Vec<Node>,
}

#[derive(Deserialize)]
struct Node {
    id: String,
}

pub(crate) fn forbidden_stack(name: &str) -> Option<&'static str> {
    ["burn", "tch"]
        .into_iter()
        .find(|root| name == *root || name.strip_prefix(root).is_some_and(|s| s.starts_with('-')))
}

/// No platform filter. Host defaults and tree rendering can omit resolved packages.
pub(crate) fn verify(root: &Path) -> Result<()> {
    let mut cargo = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args([
            "metadata",
            "--locked",
            "--all-features",
            "--format-version",
            "1",
        ])
        .current_dir(root)
        .stdout(Stdio::piped())
        .spawn()
        .context("starting cargo metadata for the tensor audit")?;
    // Inherit stderr. Drop the pipe before waiting even on a parse error so
    // a writer cannot stall. Decode only the two identity projections.
    let result = cargo
        .stdout
        .take()
        .context("missing cargo metadata output")
        .and_then(|pipe| inspect(BufReader::new(pipe)));
    let status = cargo.wait().context("waiting for cargo metadata")?;
    ensure!(status.success(), "locked cargo metadata failed ({status})");
    result
}

fn inspect(input: impl Read) -> Result<()> {
    let Metadata { packages, resolve } =
        serde_json::from_reader(input).context("invalid cargo metadata in tensor audit")?;
    let mut pending = BTreeSet::new();
    for node in &resolve.nodes {
        ensure!(
            !node.id.is_empty() && pending.insert(node.id.as_str()),
            "empty or duplicate resolved package ID"
        );
    }
    ensure!(!pending.is_empty(), "empty dependency resolution");
    let mut violations = BTreeSet::new();
    // Every ID must occur once on each side. Never infer a name from an
    // opaque package ID or from the alias used on a dependency edge.
    for package in &packages {
        ensure!(
            pending.remove(package.id.as_str()) && !package.name.is_empty(),
            "unmatched or unnamed package {}",
            package.id
        );
        if let Some(stack) = forbidden_stack(&package.name) {
            violations.insert((stack, package.name.as_str()));
        }
    }
    ensure!(
        pending.is_empty(),
        "resolved IDs without package records: {pending:?}"
    );
    if !violations.is_empty() {
        let packages = violations
            .into_iter()
            .map(|(stack, name)| format!("{stack}: {name}"))
            .collect::<Vec<_>>()
            .join(", ");
        anyhow::bail!(
            "resolved forbidden tensor packages ({packages}). Coeus owns tensor operations"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{forbidden_stack, inspect};

    #[test]
    fn forbidden_stack_matches_the_stack_and_its_crates_but_not_lookalikes() {
        for name in ["burn", "burn-tensor", "burn-backend", "burn-ndarray"] {
            assert_eq!(forbidden_stack(name), Some("burn"));
        }
        for name in ["tch", "tch-rs"] {
            assert_eq!(forbidden_stack(name), Some("tch"));
        }
        for name in [
            "burner",
            "burnaby",
            "torch-sys",
            "combustion",
            "coeus-tensor",
            "onnx-ir",
        ] {
            assert_eq!(forbidden_stack(name), None);
        }
    }

    #[test]
    fn rejects_unmatched_ids_and_repeated_packages() {
        let clean = r#"{"packages":[{"name":"burner","id":"x"}],"resolve":{"nodes":[{"id":"x"}]}}"#;
        assert!(inspect(clean.as_bytes()).is_ok());
        for invalid in [
            "",
            "{}",
            r#"{"packages":[],"resolve":{"nodes":[]}}"#,
            r#"{"packages":[],"resolve":{"nodes":[{"id":"x"}]}}"#,
            r#"{"packages":[{"name":"a","id":"x"},{"name":"b","id":"x"}],"resolve":{"nodes":[{"id":"x"}]}}"#,
        ] {
            assert!(inspect(invalid.as_bytes()).is_err());
        }
    }

    #[test]
    fn cargo_resolves_optional_foreign_target_path_through_a_renamed_edge() -> std::io::Result<()> {
        use std::fs;
        use std::process::Command;
        let root = crate::fixture::temp_root();
        for name in ["consumer", "bridge", "burn-tensor"] {
            let dir = root.join(name);
            fs::create_dir_all(dir.join("src"))?;
            fs::write(dir.join("src/lib.rs"), "//! Cargo graph fixture.\n")?;
            let edges = match name {
            "consumer" => "[workspace]\n[target.'cfg(target_arch = \"wasm32\")'.dependencies]\nbridge = { path = '../bridge', optional = true }",
            "bridge" => "[dependencies]\nrenamed = { path = '../burn-tensor', package = 'burn-tensor' }",
            _ => "",
        };
            fs::write(
                dir.join("Cargo.toml"),
                format!("[package]\nname='{name}'\nversion='0.1.0'\nedition='2021'\n{edges}\n"),
            )?;
        }
        let consumer = root.join("consumer");
        assert!(Command::new("cargo")
            .args(["generate-lockfile", "--offline"])
            .current_dir(&consumer)
            .status()?
            .success());
        let err = super::verify(&consumer).expect_err("optional transitive dependency");
        assert!(err.to_string().contains("burn: burn-tensor"), "{err}");
        fs::remove_file(consumer.join("Cargo.lock"))?;
        let error = super::verify(&consumer).expect_err("missing lock");
        assert!(error.to_string().contains("cargo metadata failed"));
        assert!(!consumer.join("Cargo.lock").exists());
        fs::remove_dir_all(root)
    }
}
