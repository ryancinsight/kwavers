//! Derived elastic identities — all delegated to `proteus::elastic::IsotropicModuli`.
//!
//! This module owns no algebra. Every formula here is the provider's; kwavers
//! only adapts the stored Lamé pair and density into the typed call and unwraps
//! the quantity back to `f64` for the existing medium API.

use aequitas::systems::si::quantities::{ElasticModulus, MassDensity};
use proteus::elastic::{IsotropicModuli, LameLambda, ShearModulus};

use super::ElasticPropertyData;

impl ElasticPropertyData {
    /// Rebuild the provider moduli from the stored Lamé pair.
    ///
    /// Every construction path (`new`, `try_from_engineering`,
    /// `try_from_wave_speeds`) already validated the pair against the
    /// provider's positive-definite domain. A panic here means the public
    /// fields were mutated into a state those constructors would have
    /// rejected — a caller bug, not a derivation failure.
    #[inline]
    fn isotropic_moduli(&self) -> IsotropicModuli<f64> {
        let lambda = LameLambda::new(ElasticModulus::from_base(self.lambda)).expect(
            "ElasticPropertyData Lamé pair is validated at construction; \
             mutating public fields outside the positive-definite domain is a caller bug",
        );
        let mu = ShearModulus::new(ElasticModulus::from_base(self.mu)).expect(
            "ElasticPropertyData Lamé pair is validated at construction; \
             mutating public fields outside the positive-definite domain is a caller bug",
        );
        IsotropicModuli::<f64>::from_lame(lambda, mu).expect(
            "ElasticPropertyData Lamé pair is validated at construction; \
             mutating public fields outside the positive-definite domain is a caller bug",
        )
    }

    /// Young's modulus `E = μ(3λ + 2μ)/(λ + μ)` (Pa).
    ///
    /// # Panics
    ///
    /// If the public `lambda`/`mu` fields have been mutated outside the
    /// positive-definite domain (`mu > 0`, `lambda + 2mu/3 > 0`) since
    /// construction validated them. Panicking is the point: the alternative is
    /// returning a number the provider never sanctioned.
    #[inline]
    #[must_use]
    pub fn youngs_modulus(&self) -> f64 {
        *self.isotropic_moduli().youngs_modulus().as_base()
    }

    /// Poisson's ratio `ν = λ/(2(λ + μ))` (dimensionless).
    ///
    /// # Panics
    ///
    /// If the public `lambda`/`mu` fields have been mutated outside the
    /// positive-definite domain (`mu > 0`, `lambda + 2mu/3 > 0`) since
    /// construction validated them. Panicking is the point: the alternative is
    /// returning a number the provider never sanctioned.
    #[inline]
    #[must_use]
    pub fn poisson_ratio(&self) -> f64 {
        *self.isotropic_moduli().poissons_ratio().as_base()
    }

    /// Bulk modulus `K = λ + 2μ/3` (Pa).
    ///
    /// # Panics
    ///
    /// If the public `lambda`/`mu` fields have been mutated outside the
    /// positive-definite domain (`mu > 0`, `lambda + 2mu/3 > 0`) since
    /// construction validated them. Panicking is the point: the alternative is
    /// returning a number the provider never sanctioned.
    #[inline]
    #[must_use]
    pub fn bulk_modulus(&self) -> f64 {
        *self.isotropic_moduli().bulk_modulus().as_base()
    }

    /// Shear modulus `μ` (Pa).
    ///
    /// # Panics
    ///
    /// If the public `lambda`/`mu` fields have been mutated outside the
    /// positive-definite domain (`mu > 0`, `lambda + 2mu/3 > 0`) since
    /// construction validated them. Panicking is the point: the alternative is
    /// returning a number the provider never sanctioned.
    #[inline]
    #[must_use]
    pub fn shear_modulus(&self) -> f64 {
        *self.isotropic_moduli().shear_modulus().as_base()
    }

    /// P-wave (compressional) speed `c_p = √((λ + 2μ)/ρ)` (m/s).
    ///
    /// # Panics
    ///
    /// If the public `lambda`/`mu`/`density` fields have been mutated outside
    /// their validated domains since construction — the moduli outside the
    /// positive-definite domain, or the density to a non-positive value.
    #[inline]
    #[must_use]
    pub fn p_wave_speed(&self) -> f64 {
        *self
            .isotropic_moduli()
            .compressional_wave_speed(MassDensity::from_base(self.density))
            .expect(
                "ElasticPropertyData density is validated positive at construction; \
                 mutating it to a non-positive value is a caller bug",
            )
            .as_base()
    }

    /// S-wave (shear) speed `c_s = √(μ/ρ)` (m/s).
    ///
    /// # Panics
    ///
    /// If the public `lambda`/`mu`/`density` fields have been mutated outside
    /// their validated domains since construction — the moduli outside the
    /// positive-definite domain, or the density to a non-positive value.
    #[inline]
    #[must_use]
    pub fn s_wave_speed(&self) -> f64 {
        *self
            .isotropic_moduli()
            .shear_wave_speed(MassDensity::from_base(self.density))
            .expect(
                "ElasticPropertyData density is validated positive at construction; \
                 mutating it to a non-positive value is a caller bug",
            )
            .as_base()
    }
}
