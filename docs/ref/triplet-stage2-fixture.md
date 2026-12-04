# Triplet-pulse Stage 2 RF fixture v1

The integration target [triplet_pulse_parity](../../crates/kwavers-analysis/tests/triplet_pulse_parity/main.rs) holds two tests.

| Test | Default run | Needs the archive | What it establishes |
|---|---|---|---|
| `point_sources::contrast_pipeline_on_point_sources` | Runs | No | `combine_methods` → `envelope_das` → `triplet_pulse_contrast` on synthesized point-source RF against values derived from the delay-and-sum definition. Phases 0 / 120 / 240 / 180° carry amplitudes 4 / 2 / 0 / 12, so the peaks are 1P = 4, PI = (4 + 12) / 2 = 8 and 3P = (4 + 2 + 0) / 3 = 2; ROI means and the dB values are recomputed independently. It does not compare with the Python prototype. |
| `stage2_image_parity_vs_prototype` | `#[ignore]`d: not executed, listed as skipped | Yes | The 36 bubble-tag, six tissue-only and three ordering oracles below against the prototype's RF. No default run, local or hosted, reports this comparison as run or passed. |

The ignored test compares the Rust reconstruction with the original Python prototype. Recovery of the archive is tracked as [KW-IMG-058](../../backlog/kw-img-058.md). As of the review of [#1178](https://github.com/ryancinsight/kwavers/pull/1178), the original RF archive, its approved digest and the Python source snapshot are outstanding. [#1119](https://github.com/ryancinsight/kwavers/pull/1119) records historical results.

## Acquisition and acceptance

| Field | Contract |
|---|---|
| Files | All 16 names formed by `rf_{tag}_ph{phase}.npy`. Tags are tissue-only `a2` and tissue-plus-cloud `a2b2`, `a2b3`, `a2b5` (2, 3, 5 µm). Phases in degrees are 0, 120, 240, 180. |
| Native samples | Float64 RF pressure in Pa, receiver × 1,800 time samples at 30 ns. Preserve every original byte, including NPY headers and any extra slab-probe rows. The first 32 rows form the aperture. The current Rust loader consumes little-endian, row-major payloads. Keep incompatible originals for investigation. |
| Reconstruction | At a fundamental of 1.74 MHz, apply 4 MHz low-pass or 2.36–2.86 MHz band-pass (1.5f₀) before coherent combination. Compute 1P = phase 0, PI = mean(0, 180), 3P = mean(0, 120, 240). Apply row-wise Hilbert envelope and nearest-sample DAS on the historical 49-depth × 57-lateral grid. |
| Oracle | The existing 36 bubble-tag mean/max and six tissue-only mean contrasts each allow an absolute difference ≤1.0 dB from the independent Python targets. Band-pass mean contrast must also satisfy 1P < PI < 3P at each radius. The executable test owns the numeric tables, geometry, ROI construction and threshold. |

## Recover and publish a version

1. On the original prototype host or backup, locate `~/workspace/kwavers-work/stage1/out`, the acquisition scripts/configuration and `meta_*.json`. Recover `stage1/analyze_stage1.py` and `stage2/contrast.py` with their imports. Preserve raw files and original records. The NPY header alone cannot establish timing, units, phase, tissue realisation or acquisition provenance.
2. Record source revision or snapshot digest, exact acquisition and analysis commands, environment/dependency versions, original seeds and any earlier checksums. If regeneration is necessary, replay the original acquisition with its pinned dependencies. Identify regenerated data explicitly. Produce expected contrasts from the original Python Stage 2 implementation. Keep its unrounded output and confirm its correspondence to the historical rounded targets.
3. Package validated originals with Python 3.11+ and NumPy. Run from the Kwavers checkout on a filesystem supporting hard links. The command creates a new archive and prints its SHA-256.

   ```sh
   python scripts/triplet_fixture.py pack "$KWAVERS_TRIPLET_STAGE1_OUT" triplet-stage2-rf-v1.zip
   ```

4. Have the acquisition provenance and resulting digest reviewed together. Publish the archive at an immutable location and pin its URL, SHA-256, fixture version and provenance record in the consumer. The ZIP contains the 16 original files and a `kwavers.triplet.stage2.rf/1` manifest of their sizes, SHA-256 digests, dtype, storage order and shapes. Keep the metadata, Python source and analysis outputs under their own reviewed digests. Issue a new identity for altered bytes.

## Retrieve and run

Once the archive is available, obtain `FIXTURE_URL` and `FIXTURE_SHA256` from the reviewed fixture lock. On a clean host with the repository's Rust toolchain, locked provider dependencies, Python and NumPy, run:

```sh
set -eu
: "${FIXTURE_URL:?immutable fixture URL required}" "${FIXTURE_SHA256:?approved SHA-256 required}"
run_dir="$(mktemp -d)"
curl --fail --silent --show-error --location "$FIXTURE_URL" -o "$run_dir/rf.zip"
python scripts/triplet_fixture.py unpack "$run_dir/rf.zip" "$FIXTURE_SHA256" "$run_dir/rf"
export KWAVERS_TRIPLET_STAGE1_OUT="$run_dir/rf" KWAVERS_TRIPLET_PRINT_PARITY=1
cargo nextest run --locked -p kwavers-analysis --run-ignored only --no-capture -E 'binary(triplet_pulse_parity) & test(=stage2_image_parity_vs_prototype)'
```

`stage2_image_parity_vs_prototype` is `#[ignore]`d because it needs this archive: a default run reports it skipped, and only `--run-ignored only` executes it (without the archive it fails at its first assertion). `cargo test ... -- <name> --exact` without `--ignored` also reports it ignored and exits 0, so it does not run the comparison.

With the variable pointing at a directory that lacks `rf_a2_ph0.npy` (or unset with no archive at the default location), the ignored test fails with a message naming the directory. For CI activation, cache the immutable archive by digest, verify it on every use, and require the ignored test to execute and pass (a skipped run does not count). Record the candidate SHA, Cargo.lock digest, archive digest and test log. The existing workspace library-test shards use `--lib`, which omits this integration target.

For visual comparison, export filtered/combined RF (32 × 1,800) and linear envelope DAS (49 × 57) from both implementations on the same verified inputs. Retain all 24 tag/band/method pairs at float64 precision. Display matched axes and scales, signed Rust-minus-Python residuals and whole-array RMS/max errors. Use the original Python code for the reference side. These comparison panels diagnose differences and leave the scalar acceptance criteria above intact.
