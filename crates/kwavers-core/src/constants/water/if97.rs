use aequitas::systems::si::{
    quantities::{Pressure, SpecificHeatCapacity, ThermodynamicTemperature, Velocity},
    units::Megapascal,
};

// IAPWS R7-97(2012), Region 1, Table 2: (pressure exponent, temperature exponent, coefficient).
const GIBBS_TERMS: [(i32, i32, f64); 34] = [
    (0, -2, 0.146_329_712_131_67),
    (0, -1, -0.845_481_871_691_14),
    (0, 0, -0.375_636_036_720_40e1),
    (0, 1, 0.338_551_691_683_85e1),
    (0, 2, -0.957_919_633_878_72),
    (0, 3, 0.157_720_385_132_28),
    (0, 4, -0.166_164_171_995_01e-1),
    (0, 5, 0.812_146_299_835_68e-3),
    (1, -9, 0.283_190_801_238_04e-3),
    (1, -7, -0.607_063_015_658_74e-3),
    (1, -1, -0.189_900_682_184_19e-1),
    (1, 0, -0.325_297_487_705_05e-1),
    (1, 1, -0.218_417_171_754_14e-1),
    (1, 3, -0.528_383_579_699_30e-4),
    (2, -3, -0.471_843_210_732_67e-3),
    (2, 0, -0.300_017_807_930_26e-3),
    (2, 1, 0.476_613_939_069_87e-4),
    (2, 3, -0.441_418_453_308_46e-5),
    (2, 17, -0.726_949_962_975_94e-15),
    (3, -4, -0.316_796_448_450_54e-4),
    (3, 0, -0.282_707_979_853_12e-5),
    (3, 6, -0.852_051_281_201_03e-9),
    (4, -5, -0.224_252_819_080_00e-5),
    (4, -2, -0.651_712_228_956_01e-6),
    (4, 10, -0.143_417_299_379_24e-12),
    (5, -8, -0.405_169_968_601_17e-6),
    (8, -11, -0.127_343_017_416_41e-8),
    (8, -6, -0.174_248_712_306_34e-9),
    (21, -29, -0.687_621_312_955_31e-18),
    (23, -31, 0.144_783_078_285_21e-19),
    (29, -38, 0.263_357_816_627_95e-22),
    (30, -39, -0.119_476_226_400_71e-22),
    (31, -40, 0.182_280_945_814_04e-23),
    (32, -41, -0.935_370_872_924_58e-25),
];

/// Pure-water saturation pressure, IF97 Region 4 Eq. 30 (273.15–647.096 K).
#[must_use]
pub fn if97_saturation_pressure(temperature: ThermodynamicTemperature) -> Pressure {
    const N: [f64; 10] = [
        0.116_705_214_527_67e4,
        -0.724_213_167_032_06e6,
        -0.170_738_469_400_92e2,
        0.120_208_247_024_70e5,
        -0.323_255_503_223_33e7,
        0.149_151_086_135_30e2,
        -0.482_326_573_615_91e4,
        0.405_113_405_420_57e6,
        -0.238_555_575_678_49,
        0.650_175_348_447_98e3,
    ];
    let kelvin = temperature.into_base();
    let theta = kelvin + N[8] / (kelvin - N[9]);
    let a = theta.mul_add(theta, N[0] * theta) + N[1];
    let b = (N[2] * theta).mul_add(theta, N[3] * theta) + N[4];
    let c = (N[5] * theta).mul_add(theta, N[6] * theta) + N[7];
    Pressure::from_unit::<Megapascal>((2.0 * c / (-b + b.mul_add(b, -4.0 * a * c).sqrt())).powi(4))
}

/// [IF97 Region 1](https://iapws.org/technical-guidance/release/IF97-Rev) liquid sound speed.
/// Returns `None` outside 273.15–623.15 K or saturation pressure through 100 MPa.
#[must_use]
pub fn if97_liquid_sound_speed(
    temperature: ThermodynamicTemperature,
    pressure: Pressure,
) -> Option<Velocity> {
    let kelvin = temperature.into_base();
    let p_mpa = pressure.in_unit::<Megapascal>();
    if !(273.15..=623.15).contains(&kelvin)
        || !(if97_saturation_pressure(temperature).in_unit::<Megapascal>()..=100.0).contains(&p_mpa)
    {
        return None;
    }
    let tau = 1386.0 / kelvin;
    let y = tau - 1.222;
    let x = 7.1 - p_mpa / 16.53;
    let (mut gp, mut gpp, mut gpt, mut gtt) = (0.0, 0.0, 0.0, 0.0);
    for (i, j, n) in GIBBS_TERMS {
        let term = n * x.powi(i) * y.powi(j);
        let pi = -f64::from(i) / x;
        let tj = f64::from(j) / y;
        gp += term * pi;
        gpp += term * pi * (-f64::from(i - 1) / x);
        gpt += term * pi * tj;
        gtt += term * tj * (f64::from(j - 1) / y);
    }
    // IF97 Eq. (1) uses 461.526 J/(kg K); Table 3 returns w²/(RT).
    let denominator = (gp - tau * gpt).powi(2) / (tau * tau * gtt) - gpp;
    let thermal_scale = SpecificHeatCapacity::from_base(461.526)
        * (temperature - ThermodynamicTemperature::from_base(0.0));
    let squared_speed = thermal_scale * (gp * gp / denominator);
    let value = squared_speed.into_base();
    (value.is_finite() && value > 0.0).then(|| squared_speed.sqrt())
}
