<a id="kw-img-058"></a>

## KW-IMG-058 — Recover the Stage 1 RF archive behind the Stage 2 prototype parity test [patch] — blocked

priority: verification; needs: none; scope: crates/kwavers-analysis/tests/triplet_pulse_parity/main.rs, docs/ref/triplet-stage2-fixture.md, scripts/triplet_fixture.py; milestone: M-imaging-capability

- **Outcome:** `stage2_image_parity_vs_prototype` executes and passes in a recorded run, so the Rust Stage 2 pipeline is compared with the Python prototype's contrast numbers on the prototype's own RF.
- **State:** the test is `#[ignore]`d because the 16 `rf_{tag}_ph{phase}.npy` files are in no repository and on no available host; a default run covers only the point-source pipeline test, which has no prototype oracle. Recovery, packaging and run procedure: `docs/ref/triplet-stage2-fixture.md`.
- **Acceptance:** an archive with its SHA-256 and acquisition provenance is published immutably and pinned in the consumer, and one run with `--run-ignored only` reports the 36 bubble-tag, six tissue-only and three ordering assertions passing at a recorded revision; the test then leaves `#[ignore]` where CI caches the archive by digest.
- **Blocker:** the archive, its approved digest and the prototype Python sources (`stage1/analyze_stage1.py`, `stage2/contrast.py`) exist only on the original prototype host or its backups; regeneration needs the original PSTD + Keller-Miksis acquisition, the tissue-only realisations and the a2b3 / a2b5 cloud definitions, which no tracked file holds. Only the a2b2 cloud is tracked (five bubble positions, seed 11: `crates/kwavers-simulation/src/imaging/triplet_pulse/tests.rs`, `prototype_a2b2_cloud`), and its Rust re-synthesis matches the saved bubble-only RF peak to +2.52 dB against a ±3 dB tolerance, not the 1 dB this test needs.
- **Re-open trigger:** the archive or its backup located (then publish per the fixture document), or the Stage 1 generator and seeds becoming tracked so the RF can be replayed.
