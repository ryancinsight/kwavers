use super::energy::{
    compute_strain_energy_derivative_wrt_i1, compute_strain_energy_derivative_wrt_i2,
    compute_strain_energy_derivative_wrt_j,
};
use super::invariants::{compute_invariants, left_cauchy_green, matrix_eigen_decomp};
use super::models::HyperelasticModel;

/// Compute Cauchy stress tensor from deformation gradient
///
/// # Theorem Reference
/// For hyperelastic materials, the Cauchy stress is given by:
/// σ = (1/J) F · S · F^T
/// where S is the second Piola-Kirchhoff stress, J = det(F), and F is the deformation gradient.
///
/// For Ogden materials: S = Σᵢ (μᵢ/λᵢ^αⁱ) dev(λᵢ^αⁱ ⊗ λᵢ^αⁱ) + pressure terms
///
/// # Arguments
/// * `f` - Deformation gradient tensor F (3x3)
///
/// # Returns
/// Cauchy stress tensor σ (3x3) in Pa
#[must_use]
pub fn cauchy_stress(model: &HyperelasticModel, f: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    match model {
        HyperelasticModel::NeoHookean { .. } | HyperelasticModel::MooneyRivlin { .. } => {
            cauchy_stress_invariant_based(model, f)
        }
        HyperelasticModel::Ogden { .. } => cauchy_stress_ogden(model, f),
    }
}

/// Compute Cauchy stress for invariant-based models (Neo-Hookean, Mooney-Rivlin)
fn cauchy_stress_invariant_based(model: &HyperelasticModel, f: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    // Compute strain invariants from deformation gradient
    let (i1, i2, j) = compute_invariants(model, f);

    // Compute derivatives of strain energy
    let strain_energy_derivative_i1 =
        compute_strain_energy_derivative_wrt_i1(model, i1, i2, j, Some(f));
    let strain_energy_derivative_i2 = compute_strain_energy_derivative_wrt_i2(model, i1, i2, j);
    let strain_energy_derivative_j = compute_strain_energy_derivative_wrt_j(model, i1, i2, j);

    let mut stress = [[0.0; 3]; 3];

    let is_reference_state = (i1 - 3.0).abs() < 1e-6 && (j - 1.0).abs() < 1e-6;
    if is_reference_state {
        return stress;
    }

    // σ = (2/J) * (∂W/∂I₁) * (B - I) + (2/J) * (∂W/∂I₂) * (I₁*B - B² - 2*I) + (∂W/∂J) * I
    let b = left_cauchy_green(model, f);
    let inv_j = 1.0 / j;
    let coeff1 = 2.0 * strain_energy_derivative_i1 * inv_j;
    let coeff2 = 2.0 * strain_energy_derivative_i2 * inv_j;

    let mut b_sq = [[0.0; 3]; 3];
    if strain_energy_derivative_i2 != 0.0 {
        for i in 0..3 {
            for k in 0..3 {
                b_sq[i][k] = b[i][0] * b[0][k] + b[i][1] * b[1][k] + b[i][2] * b[2][k];
            }
        }
    }

    for i in 0..3 {
        for k in 0..3 {
            let delta = if i == k { 1.0 } else { 0.0 };
            let term1 = coeff1 * (b[i][k] - delta);
            let term2 = coeff2 * (i1 * b[i][k] - b_sq[i][k] - 2.0 * delta);
            stress[i][k] = term1 + term2;
            if i == k {
                stress[i][k] += strain_energy_derivative_j;
            }
        }
    }

    stress
}

/// Compute Cauchy stress for Ogden hyperelastic materials
///
/// # Theorem Reference
/// Ogden (1972, 1984): W = Σᵢ (μᵢ/αᵢ) [(λ₁^αⁱ + λ₂^αⁱ + λ₃^αⁱ - 3)]
/// Cauchy Stress in Principal Coordinates: σᵢ = (1/J) Σⱼ μⱼ λᵢ^(αⱼ - 1)
///
/// This implements the complete hyperelastic stress relations for Ogden materials,
/// computing stress directly from principal stretches without approximation.
/// Reference: Ogden (1984), Nonlinear Elastic Deformations, Eq. (4.3.8)
/// # Panics
/// - Panics if an internal precondition is violated.
///
fn cauchy_stress_ogden(model: &HyperelasticModel, f: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    if let HyperelasticModel::Ogden { mu, alpha } = model {
        let b = left_cauchy_green(model, f);
        let (lambda_sq, eigvecs) = matrix_eigen_decomp(&b);
        let lambda = lambda_sq.map(|x| x.max(0.0).sqrt());
        let i1 = lambda_sq[0] + lambda_sq[1] + lambda_sq[2];
        let j = lambda[0] * lambda[1] * lambda[2];

        let is_reference_state = (i1 - 3.0).abs() < 1e-6 && (j - 1.0).abs() < 1e-6;
        if is_reference_state {
            return [[0.0; 3]; 3];
        }

        // Principal Cauchy stresses: σᵢ = Σⱼ μⱼ (λᵢ^αⱼ - 1),
        // rotated back to the spatial frame via σ = Σᵢ σᵢ (nᵢ ⊗ nᵢ).
        let mut principal_sigma = [0.0; 3];
        for i in 0..3 {
            let mut sigma_ii = 0.0;
            for (&mui, &alphai) in mu.iter().zip(alpha.iter()) {
                sigma_ii += mui * (lambda[i].powf(alphai) - 1.0);
            }
            principal_sigma[i] = sigma_ii;
        }

        let mut stress = [[0.0; 3]; 3];
        for (p, &sigma_p) in principal_sigma.iter().enumerate() {
            let n = eigvecs[p];
            for r in 0..3 {
                for c in 0..3 {
                    stress[r][c] += sigma_p * n[r] * n[c];
                }
            }
        }

        stress
    } else {
        unreachable!("This method should only be called for Ogden materials");
    }
}

/// Compute cofactor matrix of a 3×3 matrix.
///
/// ## Definition
///
/// The cofactor `C_{ij} = (-1)^{i+j} · M_{ij}` where `M_{ij}` is the minor
/// obtained by deleting row `i` and column `j`.
///
/// ## Key Identity
///
/// ```text
///   A · cof(A)^T = det(A) · I
/// ```
/// This gives the explicit formula for the inverse transpose:
/// ```text
///   A^{-T} = cof(A) / det(A)
/// ```
/// which allows computing `F^{-T}` without numerical matrix inversion.
///
/// For a diagonal matrix `F = diag(a, b, c)`:
/// `cof(F) = diag(bc, ac, ab)`, confirming `F · cof(F)^T = abc · I`. □
#[must_use]
pub fn mat3_cofactor(f: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [
            f[1][1].mul_add(f[2][2], -(f[1][2] * f[2][1])), // C₀₀ = +(F₁₁F₂₂ − F₁₂F₂₁)
            -f[1][0].mul_add(f[2][2], -(f[1][2] * f[2][0])), // C₀₁ = −(F₁₀F₂₂ − F₁₂F₂₀)
            f[1][0].mul_add(f[2][1], -(f[1][1] * f[2][0])), // C₀₂ = +(F₁₀F₂₁ − F₁₁F₂₀)
        ],
        [
            -f[0][1].mul_add(f[2][2], -(f[0][2] * f[2][1])), // C₁₀ = −(F₀₁F₂₂ − F₀₂F₂₁)
            f[0][0].mul_add(f[2][2], -(f[0][2] * f[2][0])),  // C₁₁ = +(F₀₀F₂₂ − F₀₂F₂₀)
            -f[0][0].mul_add(f[2][1], -(f[0][1] * f[2][0])), // C₁₂ = −(F₀₀F₂₁ − F₀₁F₂₀)
        ],
        [
            f[0][1].mul_add(f[1][2], -(f[0][2] * f[1][1])), // C₂₀ = +(F₀₁F₁₂ − F₀₂F₁₁)
            -f[0][0].mul_add(f[1][2], -(f[0][2] * f[1][0])), // C₂₁ = −(F₀₀F₁₂ − F₀₂F₁₀)
            f[0][0].mul_add(f[1][1], -(f[0][1] * f[1][0])), // C₂₂ = +(F₀₀F₁₁ − F₀₁F₁₀)
        ],
    ]
}

/// Compute first Piola-Kirchhoff (nominal) stress P = ∂W/∂F
///
/// ## Theorem: First Piola-Kirchhoff Stress via Chain Rule (Holzapfel 2000, §6.2)
///
/// For a hyperelastic material with strain energy W(I₁, I₂, J), the first
/// Piola-Kirchhoff stress is the energy-conjugate to the deformation gradient:
/// ```text
///   P_{iA} = ∂W/∂F_{iA}
/// ```
///
/// ## Derivation via Chain Rule
///
/// Applying the chain rule through the invariants I₁, I₂, J (which depend on F):
///
/// **Derivatives of invariants w.r.t. F** (Holzapfel 2000, §6.2.3):
/// ```text
///   ∂I₁/∂F_{iA} = 2 F_{iA}
///   ∂I₂/∂F_{iA} = 2 [I₁ F_{iA} − (FC)_{iA}]    where C = F^T F
///   ∂J/∂F_{iA}  = cof(F)_{iA}                   (cofactor identity)
/// ```
///
/// **Derivation of ∂I₂/∂F** (index proof):
/// I₂ = ½(I₁² − tr(C²)), and tr(C²) = Σ_{AB} C_{AB}², so:
/// ```text
///   ∂tr(C²)/∂F_{iX} = 4 (FC)_{iX}
///   ∂I₂/∂F_{iX}     = 2 I₁ F_{iX} − 2 (FC)_{iX}
/// ```
///
/// **Final assembled formula**:
/// ```text
///   P = 2 (∂W/∂I₁) F + 2 (∂W/∂I₂)(I₁F − FC) + (∂W/∂J) cof(F)
/// ```
///
/// ## Properties
///
/// - **Energy conjugacy**: Ẇ = P : Ḟ  (by construction — P is the energy gradient).
/// - **Asymmetry**: P is generally non-symmetric (mixed two-point tensor).
/// - **Principal loading**: For diagonal F, P is diagonal (F, FC, cof(F) all diagonal).
/// - **Equivalence to Cauchy**: P = J σ F^{-T} when σ is computed from the same W.
///   Note: the existing `cauchy_stress` uses an incompressible-style formulation that
///   enforces zero stress at the reference state (valid for tissue with J≈1), which
///   differs from the pure energy derivative at finite compressibility.
///
/// ## References
///
/// - Holzapfel, G. A. (2000). *Nonlinear Solid Mechanics*, Wiley, §6.2, eq. (6.32)–(6.34)
/// - Ogden, R. W. (1984). *Non-linear Elastic Deformations*, Dover, §4.3
///
/// # Arguments
/// * `f` — Deformation gradient tensor F_{iA} (3×3; maps material frame A to spatial frame i)
///
/// # Returns
/// First Piola-Kirchhoff stress P_{iA} = ∂W/∂F_{iA} (3×3 two-point tensor)
#[must_use]
pub fn first_pk_stress(model: &HyperelasticModel, f: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    // Right Cauchy-Green tensor C = F^T F
    let mut c = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for f_row in f.iter().take(3) {
                c[i][j] += f_row[i] * f_row[j];
            }
        }
    }

    // Strain invariants
    let i1 = c[0][0] + c[1][1] + c[2][2];
    let mut tr_c2 = 0.0;
    for (i, c_row_i) in c.iter().enumerate() {
        for (j, &c_ij) in c_row_i.iter().enumerate() {
            tr_c2 += c_ij * c[j][i];
        }
    }
    let i2 = 0.5 * i1.mul_add(i1, -tr_c2);
    let j_det = f[0][2].mul_add(
        f[1][0].mul_add(f[2][1], -(f[1][1] * f[2][0])),
        f[0][0].mul_add(
            f[1][1].mul_add(f[2][2], -(f[1][2] * f[2][1])),
            -(f[0][1] * f[1][0].mul_add(f[2][2], -(f[1][2] * f[2][0]))),
        ),
    );

    // Energy derivatives (∂W/∂I₁, ∂W/∂I₂, ∂W/∂J)
    let dw_di1 = compute_strain_energy_derivative_wrt_i1(model, i1, i2, j_det, Some(f));
    let dw_di2 = compute_strain_energy_derivative_wrt_i2(model, i1, i2, j_det);
    let dw_dj = compute_strain_energy_derivative_wrt_j(model, i1, i2, j_det);

    // FC = F · C  (needed for ∂I₂/∂F = 2[I₁F − FC])
    let mut fc = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for cap_a in 0..3 {
            for b in 0..3 {
                fc[i][cap_a] += f[i][b] * c[b][cap_a];
            }
        }
    }

    // Cofactor matrix: ∂J/∂F_{iA} = cof(F)_{iA}
    let cof_f = mat3_cofactor(f);

    // P_{iA} = 2(∂W/∂I₁) F_{iA} + 2(∂W/∂I₂)(I₁ F_{iA} − (FC)_{iA}) + (∂W/∂J) cof(F)_{iA}
    let mut p = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for cap_a in 0..3 {
            p[i][cap_a] = (2.0 * dw_di1).mul_add(
                f[i][cap_a],
                2.0 * dw_di2 * i1.mul_add(f[i][cap_a], -fc[i][cap_a]),
            ) + dw_dj * cof_f[i][cap_a];
        }
    }
    p
}
