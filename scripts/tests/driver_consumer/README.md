# External Driver qualification

This standalone Cargo workspace targets exactly `kwavers-driver 0.10.0`. Cargo enables Driver's actual default through the consumer's `io` feature. The `kwavers` feature forwards only the Transducer feature. Each matrix cell is a separate invocation. The replay verifies one registry identity per Electra dependency and checks that Driver links all five in every cell. The test binary imports Driver through the public crate API.

Use Rust 1.97.0, cargo-nextest and Python 3.12 or newer. After publication, run the registry check from this directory.

```sh
python3 replay.py --output /tmp/driver-published-results --bench
```

The runner resolves a fresh registry graph once, saves its Cargo.lock in the output directory and uses it with `--locked` for every cell. Read each cell's log for the assertion and input, and `results.json` for the activated features, direct dependencies, registry identities, archive checksum and exit codes. A release candidate passes when all cells exit successfully. Nextest terminates an individual test at 60 seconds. The benchmark is informational.

To rehearse a packaged candidate, give the same runner an archive. For example:

```sh
python3 replay.py --archive /path/to/kwavers-driver-0.10.0.crate --output /tmp/driver-preview-results --bench
```

The runner copies the consumer to a temporary directory, extracts the candidate, and changes only Driver's dependency to the exact unpacked archive. All transitive dependencies must resolve to crates.io. The registry replay requires all dependencies from crates.io. Cargo verifies downloaded archives against registry checksums, and the replay records the driver checksum. A candidate rehearsal cannot supply a registry receipt for an unpublished version.

For a coordinated release, run `python3 scripts/tests/driver_consumer/cohort.py` from the workspace root. Invoke replay from the same root with `--archive` and `--cohort`. Cargo packages Driver together with every versioned workspace dependency. The consumer extracts those archives, checks the package names and versions, records their digests and admits exactly the expected local packages for each feature set. All external dependencies still come from crates.io. Leave out both flags to test the public release.

The pair fixture uses the published 6/2 mm and 6/6.3 mm route lengths, plus the two-layer 6+2 versus 2+6 mm layout. The tests read individual audit counters. Other board rules can flag these small, open-ended layouts. Power and thermal tests model a capacitive channel at 2 MHz and check each heat path against its per-cycle energy. The synthetic 96-lane handoff compares unity modulation with a 90° return-to-zero waveform on four tiles. It checks shortest dwell and resistor margins before running the selected simulator. No hardware measurements enter these tests. The KiCad tests save a two-pin interface and inspect PCB tracks, net labels, project settings and errors. The performance harness measures 96-lane PCB and project-string emission.

The matrix can also be run manually after `cargo +1.97.0 generate-lockfile` with `cargo +1.97.0 nextest run --locked --no-fail-fast` and these four flag sets, in order: `--no-default-features`, no flags, `--no-default-features --features kwavers`, and `--all-features`.
