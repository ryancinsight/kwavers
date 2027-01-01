//! Canonical source in Atlas tools/xtask-policy/src. Update there and copy verbatim.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub(super) fn temp_root() -> PathBuf {
    reserve(&std::env::temp_dir())
}

fn reserve(parent: &Path) -> PathBuf {
    // Only a successful mkdir conveys ownership. Equal clock readings and
    // stale trees from a reused process ID cannot grant two owners.
    for index in 0..=usize::MAX {
        let path = parent.join(format!("atlas-migration-{}-{index}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return path,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => panic!("cannot reserve {}: {error}", path.display()),
        }
    }
    panic!("exhausted migration test directory names")
}

#[test]
fn a_second_reservation_leaves_the_first_tree_intact() -> std::io::Result<()> {
    let parent = temp_root();
    let first = reserve(&parent);
    fs::write(first.join("Cargo.toml"), "[dependencies]")?;
    let second = reserve(&parent);
    assert_ne!(first, second);
    assert!(fs::read_dir(&second)?.next().is_none());
    assert_eq!(
        fs::read_to_string(first.join("Cargo.toml"))?,
        "[dependencies]"
    );
    fs::remove_dir_all(parent)
}
