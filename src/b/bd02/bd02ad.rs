//! BD02AD: benchmark examples of discrete-time descriptor systems (DTDSX) (SSS-BD02AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::Mat;

/// Kind of parameter values for parameter-dependent and scalable examples
/// (Fortran DEF). Not referenced for group 1 examples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bd02Def {
    /// `'D'`: default values from the DTDSX collection; DPAR/IPAR are overwritten.
    Default,
    /// `'N'`: values supplied in DPAR/IPAR are used.
    User,
}

/// Generated system `E x_{k+1} = A x_k + B u_k`, `y_k = C x_k + D u_k`.
#[derive(Debug, Clone)]
pub struct Bd02adSystem {
    /// Availability flags (Fortran VEC): `vec[3]` is true iff E is not the
    /// identity, `vec[7]` is true iff D is not zero; the others are always true.
    pub vec: [bool; 8],
    pub e: Mat<f64>,
    pub a: Mat<f64>,
    pub b: Mat<f64>,
    pub c: Mat<f64>,
    pub d: Mat<f64>,
    /// Short description of the example (Fortran NOTE).
    pub note: &'static str,
}

// Embedded copies of the DTDSX data files BD021nn.dat (A then B, row by row;
// BD02112 holds D), so the routine needs no file system access.
const BD02106: &str = " 9.98D-1 6.70D-2 0.00D0 0.00D0 -6.70D-2 9.98D-1 0.00D0 0.00D0 0.00D0 0.00D0 9.98D-1 1.53D-1 0.00D0 0.00D0 -1.53D-1 9.98D-1 3.30D-3 2.00D-2 1.00D-1 -7.00D-4 4.00D-2 7.30D-3 -2.80D-3 1.00D-1 ";
const BD02107: &str = " 9.8475D-1 -7.9903D-2 9.0540D-4 -1.0765D-3 4.1588D-2 9.9899D-1 -3.5855D-2 1.2684D-2 -5.4662D-1 4.4916D-2 -3.2991D-1 1.9318D-1 2.6624D0 -1.0045D-1 -9.2455D-1 -2.6325D-1 3.7112D-3 7.3610D-4 -8.7051D-2 9.3411D-6 -1.19844D0 -4.1378D-4 -3.1927D0 9.2535D-4 ";
const BD02108: &str = " -6.0D-01 -2.2D0 -3.6D0 -5.400018D0 1.0D0 6.0D-01 8.0D-01 3.399982D0 0.0D0 1.0D0 1.8D0 3.799982D0 0.0D0 0.0D0 0.0D0 -9.99982D-1 1.0D0 -1.0D0 -1.0D0 -1.0D0 0.0D0 1.0D0 -1.0D0 -1.0D0 0.0D0 0.0D0 1.0D0 -1.0D0 0.0D0 0.0D0 0.0D0 1.0D0 ";
const BD02109: &str = " 9.5407D-1 1.9643D-2 3.5970D-3 6.7300D-4 1.9000D-4 4.0849D-1 4.1317D-1 1.6084D-1 4.4679D-2 1.1971D-2 1.2217D-1 2.6326D-1 3.6149D-1 1.5930D-1 1.2383D-1 4.1118D-2 1.2858D-1 2.7209D-1 2.1442D-1 4.0976D-1 1.3050D-3 5.8080D-3 1.8750D-2 3.6162D-2 9.4280D-1 4.3400D-4 -1.2200D-4 2.6606D-2 -1.0453D-2 3.7530D-2 -5.5100D-2 3.6076D-2 -6.6000D-2 4.6170D-3 -9.1480D-3 ";
const BD02111: &str = " 8.701D-1 1.350D-1 1.159D-2 5.014D-4 -3.722D-2 3.484D-4 0.000D0 4.242D-3 7.249D-3 7.655D-2 8.974D-1 1.272D-2 5.504D-4 -4.016D-2 3.743D-4 0.000D0 4.530D-3 7.499D-3 -1.272D-1 3.575D-1 8.170D-1 1.455D-3 -1.028D-1 9.870D-4 0.000D0 1.185D-2 1.872D-2 -3.635D-1 6.339D-1 7.491D-2 7.966D-1 -2.735D-1 2.653D-3 0.000D0 3.172D-2 4.882D-2 -9.600D-1 1.6459D0 -1.289D-1 -5.597D-3 7.142D-2 7.108D-3 0.000D0 8.452D-2 1.259D-1 -6.644D-1 1.1296D-1 -8.889D-2 -3.854D-3 8.447D-2 1.360D-2 0.000D0 1.443D-1 1.016D-1 -4.102D-1 6.930D-1 -5.471D-2 -2.371D-3 6.649D-2 1.249D-2 1.063D-4 9.997D-2 6.967D-2 -1.799D-1 3.017D-1 -2.393D-2 -1.035D-3 6.059D-2 2.216D-2 0.000D0 2.139D-1 3.554D-2 -3.451D-1 5.804D-1 -4.596D-2 -1.989D-3 1.056D-1 1.986D-2 0.000D0 2.191D-1 2.152D-1 4.760D-4 -5.701D-5 -8.368D-3 8.790D-5 -4.773D-4 -2.730D-4 1.482D-4 -1.312D-3 8.876D-4 3.892D-4 -3.513D-3 2.480D-3 1.034D-3 -9.275D-3 6.680D-3 7.203D-4 -6.159D-3 3.834D-3 4.454D-4 -3.683D-3 2.029D-3 1.971D-4 -1.554D-3 6.937D-4 3.773D-4 -3.028D-3 1.469D-3 ";
const BD02112: &str = " 0.000D+00 0.000D+00 0.000D+00 -2.230D-01 1.850D+00 -5.420D-01 2.830D+01 2.040D+02 6.870D+01 -5.210D+00 -8.430D-01 -2.850D-01 -1.010D-01 -6.750D+00 -2.460D-01 ";

fn numbers(s: &str) -> impl Iterator<Item = f64> + '_ {
    s.split_whitespace()
        .map(|t| t.replace(['D', 'd'], "E").parse::<f64>().expect("embedded BD02 data"))
}

/// Fill `m` row by row from `it` (Fortran list-directed READ order).
fn fill(m: &mut Mat<f64>, it: &mut impl Iterator<Item = f64>) {
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            m[(i, j)] = it.next().expect("embedded BD02 data");
        }
    }
}

/// DLASET('A', r, c, off, diag).
fn set(r: usize, c: usize, off: f64, diag: f64) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| if i == j { diag } else { off })
}

/// BD02AD: generate the DTDSX benchmark example `nr = [group, number]`.
///
/// `dpar` (first 3 entries, Example 2.1) and `ipar` (first entry, Example
/// 3.1) are read when `def` is `User` and overwritten with the defaults when
/// `def` is `Default`; they need not be set otherwise. Errors: unknown
/// example (`IllegalArgument("NR")`), illegal parameter values
/// (`IllegalArgument("DPAR")` / `("IPAR")`). The Fortran data-file failure
/// (INFO = 1) cannot occur because the data files are embedded.
///
/// Purpose: Port of SLICOT BD02AD.
/// Rationale: Data files are embedded so the library needs no working-directory files.
/// Reference: Req: SSS-BD02AD, plans/20261218_173616_complete-slicot-port.md
pub fn bd02ad(
    def: Bd02Def,
    nr: [i32; 2],
    dpar: &mut [f64],
    ipar: &mut [i32],
) -> Result<Bd02adSystem> {
    let mut vec = [true, true, true, false, true, true, true, false];
    let z = |r, c| Mat::<f64>::zeros(r, c);
    let bad_nr = Err(Error::IllegalArgument("NR"));
    let (note, n, m, p);
    let (mut a, mut b, mut c, mut d);
    match nr[0] {
        1 => {
            (note, n, m, p) = match nr[1] {
                1 => ("Laub 1979, Ex. 2: uncontrollable-unobservable data", 2, 1, 1),
                2 => ("Laub 1979, Ex. 3", 2, 2, 2),
                3 => ("Van Dooren 1981, Ex. II", 2, 1, 1),
                4 => ("Ionescu/Weiss 1992", 2, 2, 2),
                5 => ("Jonckheere 1981", 2, 1, 2),
                6 => ("Ackerson/Fu 1970: satellite control problem", 4, 2, 4),
                7 => ("Litkouhi 1983: system with slow and fast modes", 4, 2, 4),
                8 => ("Lu/Lin 1993, Ex. 4.3", 4, 4, 4),
                9 => ("Gajic/Shen 1993, Section 2.7.4: chemical plant", 5, 2, 5),
                10 => ("Davison/Wang 1974", 6, 2, 2),
                11 => ("Patnaik et al. 1980: tubular ammonia reactor", 9, 3, 2),
                12 => ("Smith 1969: two-stand cold rolling mill", 10, 3, 5),
                _ => return bad_nr,
            };
            a = z(n, n);
            b = z(n, m);
            c = set(p, n, 0.0, 1.0);
            d = z(p, m);
            match nr[1] {
                1 => {
                    a = faer::mat![[4.0, 3.0], [-4.5, -3.5]];
                    b = set(n, m, -1.0, 1.0);
                    c = faer::mat![[3.0, 2.0]];
                }
                2 => {
                    a[(0, 0)] = 0.9512;
                    a[(1, 1)] = 0.9048;
                    b = faer::mat![[4.877, 4.877], [-1.1895, 3.569]];
                }
                3 => {
                    a = faer::mat![[2.0, -1.0], [1.0, 0.0]];
                    b = set(n, m, 0.0, 1.0);
                    c = set(p, n, 1.0, 0.0);
                }
                4 => {
                    a[(0, 1)] = 1.0;
                    a[(1, 1)] = -1.0;
                    b = set(n, m, 0.0, 1.0);
                    b[(1, 0)] = 2.0;
                }
                5 => {
                    a[(0, 1)] = 1.0;
                    b = set(n, m, 1.0, 0.0);
                }
                8 => {
                    // DLASET('U', ...) sets only the upper triangle; the strict
                    // lower part is not set by the Fortran and is zero here.
                    c = Mat::from_fn(p, n, |i, j| if i <= j { 1.0 } else { 0.0 });
                    c[(0, 2)] = 2.0;
                    c[(0, 3)] = 4.0;
                    c[(1, 3)] = 2.0;
                }
                10 => {
                    vec[7] = true;
                    for (i, j) in [(0, 1), (1, 2), (3, 4), (4, 5)] {
                        a[(i, j)] = 1.0;
                    }
                    b[(2, 0)] = 1.0;
                    b[(5, 1)] = 1.0;
                    c = z(p, n);
                    c[(0, 0)] = 1.0;
                    c[(0, 1)] = 1.0;
                    c[(1, 3)] = 1.0;
                    c[(1, 4)] = -1.0;
                    d[(0, 0)] = 1.0;
                    d[(1, 0)] = 1.0;
                }
                11 => {
                    c = z(p, n);
                    c[(0, 0)] = 1.0;
                    c[(1, 4)] = 1.0;
                }
                12 => {
                    vec[7] = true;
                    for i in 1..n {
                        a[(i, i - 1)] = 1.0;
                    }
                    a[(0, 9)] = 0.112;
                    b[(0, 0)] = 2.76;
                    b[(0, 1)] = -1.35;
                    b[(0, 2)] = -0.46;
                    c = z(p, n);
                    c[(0, 0)] = 1.0;
                    c[(1, 9)] = 0.894;
                    c[(2, 9)] = -16.93;
                    c[(3, 9)] = 0.07;
                    c[(4, 9)] = 0.398;
                    fill(&mut d, &mut numbers(BD02112));
                }
                _ => {}
            }
            let data = match nr[1] {
                6 => Some(BD02106),
                7 => Some(BD02107),
                8 => Some(BD02108),
                9 => Some(BD02109),
                11 => Some(BD02111),
                _ => None,
            };
            if let Some(s) = data {
                let mut it = numbers(s);
                fill(&mut a, &mut it);
                fill(&mut b, &mut it);
            }
        }
        2 => {
            if nr[1] != 1 {
                return bad_nr;
            }
            note = "Pappas et al. 1980: process control of paper machine";
            if def == Bd02Def::Default {
                dpar[..3].copy_from_slice(&[1.0e8, 1.0, 1.0]);
            }
            if dpar[0] == 0.0 {
                return Err(Error::IllegalArgument("DPAR"));
            }
            (n, m, p) = (4, 1, 1);
            let temp = dpar[1] / dpar[0];
            a = z(n, n);
            for i in 1..n {
                a[(i, i - 1)] = 1.0;
            }
            a[(0, 0)] = 1.0 - temp;
            b = z(n, m);
            b[(0, 0)] = dpar[2] * temp;
            c = z(p, n);
            c[(0, 3)] = 1.0;
            d = z(p, m);
        }
        3 => {
            if nr[1] != 1 {
                return bad_nr;
            }
            note = "Pappas et al. 1980, Ex. 3";
            if def == Bd02Def::Default {
                ipar[0] = 100;
            }
            if ipar[0] < 2 {
                return Err(Error::IllegalArgument("IPAR"));
            }
            n = ipar[0] as usize;
            (m, p) = (1, n);
            a = z(n, n);
            for i in 0..n - 1 {
                a[(i, i + 1)] = 1.0;
            }
            b = z(n, m);
            b[(n - 1, 0)] = 1.0;
            c = set(p, n, 0.0, 1.0);
            d = z(p, m);
        }
        _ => return bad_nr,
    }
    Ok(Bd02adSystem { vec, e: set(n, n, 0.0, 1.0), a, b, c, d, note })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_group1_shapes() {
        let dims = [
            (2, 1, 1), (2, 2, 2), (2, 1, 1), (2, 2, 2), (2, 1, 2), (4, 2, 4),
            (4, 2, 4), (4, 4, 4), (5, 2, 5), (6, 2, 2), (9, 3, 2), (10, 3, 5),
        ];
        for (k, &(n, m, p)) in dims.iter().enumerate() {
            let s = bd02ad(Bd02Def::Default, [1, k as i32 + 1], &mut [0.0; 7], &mut [0]).unwrap();
            assert_eq!((s.a.nrows(), s.b.nrows(), s.b.ncols(), s.c.nrows(), s.c.ncols()), (n, n, m, p, n));
            assert_eq!((s.d.nrows(), s.d.ncols(), s.e.nrows()), (p, m, n));
            assert_eq!(s.vec[7], k == 9 || k == 11);
        }
    }

    #[test]
    fn data_files_loaded() {
        let s = bd02ad(Bd02Def::Default, [1, 11], &mut [0.0; 7], &mut [0]).unwrap();
        assert_eq!(s.a[(6, 6)], 1.063e-4);
        assert_eq!(s.a[(8, 8)], 2.152e-1);
        assert_eq!(s.b[(8, 2)], 1.469e-3);
        let s = bd02ad(Bd02Def::Default, [1, 12], &mut [0.0; 7], &mut [0]).unwrap();
        assert_eq!(s.d[(2, 1)], 204.0);
    }

    #[test]
    fn parameters_and_errors() {
        let mut dp = [0.0; 7];
        let s = bd02ad(Bd02Def::Default, [2, 1], &mut dp, &mut [0]).unwrap();
        assert_eq!(dp[0], 1.0e8);
        assert_eq!(s.a[(0, 0)], 1.0 - 1.0e-8);
        let mut ip = [0];
        let s = bd02ad(Bd02Def::Default, [3, 1], &mut [0.0; 7], &mut ip).unwrap();
        assert_eq!((ip[0], s.a.nrows()), (100, 100));
        let err = |d, nr: [i32; 2], ip: i32| bd02ad(d, nr, &mut [0.0; 7], &mut [ip]).unwrap_err();
        assert_eq!(err(Bd02Def::User, [3, 1], 1), Error::IllegalArgument("IPAR"));
        assert_eq!(err(Bd02Def::User, [2, 1], 0), Error::IllegalArgument("DPAR"));
        assert_eq!(err(Bd02Def::User, [1, 13], 0), Error::IllegalArgument("NR"));
        assert_eq!(err(Bd02Def::User, [4, 1], 0), Error::IllegalArgument("NR"));
    }
}
