//! Element cross-talk modeling for realistic phased array behavior
//!
//! Models acoustic and electrical coupling between array elements

use leto::{Array1, Array2};

/// Farthest element offset `|i − j|` that couples: nearest and second-nearest
/// neighbours. Both the matrix build and [`CrosstalkModel::coupled`] use it, so
/// the visited band always covers every non-zero entry.
const COUPLING_REACH: usize = 2;

/// Cross-talk model for element coupling
#[derive(Debug, Clone)]
pub struct CrosstalkModel {
    /// Coupling coefficient
    coefficient: f64,
    /// Number of elements
    num_elements: usize,
    /// Coupling matrix
    coupling_matrix: Array2<f64>,
}

impl CrosstalkModel {
    /// Create cross-talk model
    #[must_use]
    pub fn create(num_elements: usize, coefficient: f64) -> Self {
        let coupling_matrix = Self::build_coupling_matrix(num_elements, coefficient);

        Self {
            coefficient,
            num_elements,
            coupling_matrix,
        }
    }

    /// Build the banded coupling matrix: `C_ii = 1` and `C_ij = κ^|i−j|` for
    /// `0 < |i−j| ≤ COUPLING_REACH` (nearest neighbour `κ`, second-nearest
    /// `κ²`), zero elsewhere.
    fn build_coupling_matrix(n: usize, coefficient: f64) -> Array2<f64> {
        let mut matrix = Array2::zeros([n, n]);
        for i in 0..n {
            for j in Self::band(i, n) {
                // |i − j| ≤ COUPLING_REACH, so the exponent always fits in i32.
                let offset = i.abs_diff(j) as i32;
                matrix[[i, j]] = coefficient.powi(offset);
            }
        }
        matrix
    }

    /// Columns `j` with `|i − j| ≤ COUPLING_REACH`: the only possibly non-zero
    /// entries of row `i` of the coupling matrix. Requires `i < n`.
    fn band(i: usize, n: usize) -> std::ops::RangeInclusive<usize> {
        i.saturating_sub(COUPLING_REACH)..=(i + COUPLING_REACH).min(n - 1)
    }

    /// Apply cross-talk to element signals
    #[must_use]
    pub fn apply(&self, signals: &Array1<f64>) -> Array1<f64> {
        let mut output = Array1::zeros([self.num_elements]);
        for i in 0..self.num_elements {
            output[i] = self.coupled(i, |j| signals[j]);
        }
        output
    }

    /// Coupled drive of element `i`, `Σ_j C_ij e_j`, evaluating `drive(j)` only
    /// for the elements actually coupled to `i`.
    ///
    /// Only the band `|i − j| ≤ COUPLING_REACH` is visited, so a field point
    /// costs `O(N)` rather than `O(N²)` for an `N`-element array.
    pub fn coupled(&self, i: usize, mut drive: impl FnMut(usize) -> f64) -> f64 {
        Self::band(i, self.num_elements)
            .map(|j| (self.coupling_matrix[[i, j]], j))
            .filter(|&(coupling, _)| coupling != 0.0)
            .map(|(coupling, j)| coupling * drive(j))
            .sum()
    }

    /// Calculate isolation between elements in dB
    #[must_use]
    pub fn isolation_db(&self, element1: usize, element2: usize) -> f64 {
        if element1 == element2 {
            0.0
        } else {
            let coupling = self.coupling_matrix[[element1, element2]];
            if coupling > 0.0 {
                20.0 * coupling.log10()
            } else {
                f64::NEG_INFINITY // Perfect isolation
            }
        }
    }

    /// Update coupling coefficient
    pub fn set_coefficient(&mut self, coefficient: f64) {
        self.coefficient = coefficient;
        self.coupling_matrix = Self::build_coupling_matrix(self.num_elements, coefficient);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coupling_matrix_symmetry() {
        let model = CrosstalkModel::create(5, 0.1);

        // Check symmetry
        for i in 0..5 {
            for j in 0..5 {
                assert_eq!(
                    model.coupling_matrix[[i, j]],
                    model.coupling_matrix[[j, i]],
                    "Coupling matrix should be symmetric"
                );
            }
        }
    }

    /// The banded sum of `coupled` must equal the full `Σ_j C_ij e_j` over all
    /// `N` columns, i.e. no non-zero entry lies outside the visited band.
    #[test]
    fn banded_coupling_matches_full_matrix_sum() {
        for n in [1, 2, 3, 4, 5, 64] {
            let model = CrosstalkModel::create(n, 0.3);
            let drive = |j: usize| (j as f64).mul_add(0.37, 1.0).sin();
            for i in 0..n {
                let full: f64 = (0..n)
                    .map(|j| model.coupling_matrix[[i, j]] * drive(j))
                    .sum();
                let banded = model.coupled(i, drive);
                assert!(
                    (banded - full).abs() <= 1e-15 * full.abs().max(1.0),
                    "n = {n}, i = {i}: banded {banded} vs full {full}"
                );
                for j in (0..n).filter(|j| !CrosstalkModel::band(i, n).contains(j)) {
                    assert_eq!(model.coupling_matrix[[i, j]], 0.0, "C[{i}, {j}]");
                }
            }
        }
    }

    #[test]
    fn test_diagonal_unity() {
        let model = CrosstalkModel::create(5, 0.1);

        // Check diagonal elements are 1
        for i in 0..5 {
            assert_eq!(
                model.coupling_matrix[[i, i]],
                1.0,
                "Diagonal elements should be 1"
            );
        }
    }
}
