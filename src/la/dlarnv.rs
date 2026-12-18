//! DLARNV: vector of random numbers from the LAPACK DLARUV generator.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// Distribution of DLARNV numbers (IDIST).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dist {
    /// IDIST = 1: uniform (0,1).
    Uniform01,
    /// IDIST = 2: uniform (-1,1).
    Uniform11,
    /// IDIST = 3: normal (0,1).
    Normal,
}

const MOD48: u64 = (1 << 48) - 1;
/// DLARUV multiplier 33952834046453 (Fishman), the first row of its table.
const MULT: u64 = 33_952_834_046_453;

/// Purpose: Reproduce the DLARUV sequence so a seeded SLICOT run gives the Fortran numbers.
/// Rationale: DLARUV's 128-row table holds MULT^i mod 2^48 and its seed ends at the last
/// value, which equals stepping the 48-bit congruential generator once per number.
/// Assumptions: seed entries in 0..4095 and seed[3] odd, as LAPACK requires.
fn next(seed: &mut [i32; 4]) -> f64 {
    let s = seed.iter().fold(0u64, |acc, &p| (acc << 12) | p as u64);
    let v = s.wrapping_mul(MULT) & MOD48;
    for (k, p) in seed.iter_mut().enumerate() {
        *p = ((v >> (12 * (3 - k))) & 4095) as i32;
    }
    v as f64 / (1u64 << 48) as f64
}

/// DLARNV: fill `x` with random numbers of distribution `dist`, updating `seed`.
/// Normal numbers use the Box-Muller form of DLARNV (two uniforms each).
pub fn dlarnv(dist: Dist, seed: &mut [i32; 4], x: &mut [f64]) -> Result<()> {
    if seed.iter().any(|&p| !(0..4096).contains(&p)) || seed[3] % 2 == 0 {
        return Err(Error::IllegalArgument("ISEED"));
    }
    // DLARNV draws in chunks of 64 (normal: 2*64 uniforms, taken in consecutive pairs).
    for chunk in x.chunks_mut(64) {
        let il = chunk.len();
        let nu = if dist == Dist::Normal { 2 * il } else { il };
        let u: Vec<f64> = (0..nu).map(|_| next(seed)).collect();
        for (i, xi) in chunk.iter_mut().enumerate() {
            *xi = match dist {
                Dist::Uniform01 => u[i],
                Dist::Uniform11 => 2.0 * u[i] - 1.0,
                Dist::Normal => (-2.0 * u[2 * i].ln()).sqrt() * (std::f64::consts::TAU * u[2 * i + 1]).cos(),
            };
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_value_is_multiplier_ratio() {
        let mut seed = [0, 0, 0, 1];
        let mut x = [0.0; 2];
        dlarnv(Dist::Uniform01, &mut seed, &mut x).unwrap();
        assert_eq!(x[0], MULT as f64 / (1u64 << 48) as f64);
        // Second value: seed * MULT^2.
        let v2 = MULT.wrapping_mul(MULT) & MOD48;
        assert_eq!(x[1], v2 as f64 / (1u64 << 48) as f64);
        assert_eq!(seed.iter().fold(0u64, |a, &p| (a << 12) | p as u64), v2);
        let mut y = [0.0; 200];
        dlarnv(Dist::Uniform11, &mut [1, 2, 3, 5], &mut y).unwrap();
        assert!(y.iter().all(|v| (-1.0..1.0).contains(v)));
        assert!(dlarnv(Dist::Normal, &mut [1, 2, 3, 4], &mut y).is_err());
    }
}
