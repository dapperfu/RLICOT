//! MD03BF: FCN callback of the MD03BD example (Moré, Garbow, Hillstrom
//! problem with m = 15, n = 3) (SSS-MD03BF).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatMut;

const Y: [f64; 15] =
    [0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.1, 4.39];

/// What [`md03bf`] produced for the requested IFLAG.
#[derive(Debug, Clone, PartialEq)]
pub enum Md03bfOut {
    /// IFLAG = 1: error vector written to `e`.
    Errors,
    /// IFLAG = 2: Jacobian written to `j`; NFEVL = 0 function evaluations used.
    Jacobian { nfevl: usize },
    /// IFLAG = 3: LDJ and the workspace sizes IPAR(1:5) for MD03BD.
    Sizes { ldj: usize, ipar: [usize; 5] },
    /// IFLAG = 0: Euclidean norm of the current error `e` (Fortran prints it).
    Norm(f64),
}

fn denoms(i: usize, x: &[f64]) -> (f64, f64, f64) {
    let t1 = (i + 1) as f64;
    let t2 = (15 - i) as f64;
    let t3 = if i + 1 > 8 { t2 } else { t1 };
    (t1, t2 * x[1] + t3 * x[2], if i + 1 > 8 { t2 } else { t1 })
}

/// Purpose: Evaluate the error functions (IFLAG = 1), Jacobian (IFLAG = 2),
/// workspace sizes (IFLAG = 3) or error norm (IFLAG = 0) of the MD03BD test
/// problem at `x` (length 3); `e` has length 15, `j` is 15-by-3. Arguments
/// not used by the IFLAG are not referenced.
/// Constraints: IFLAG = 0 returns the norm instead of writing to unit 1.
/// Reference: Req: SSS-MD03BF, plans/20261218_173616_complete-slicot-port.md
pub fn md03bf(iflag: i32, m: usize, n: usize, x: &[f64], e: &mut [f64], mut j: MatMut<'_, f64>) -> Result<Md03bfOut> {
    match iflag {
        1 => {
            if x.len() < 3 {
                return Err(Error::IllegalArgument("X"));
            }
            if e.len() < 15 {
                return Err(Error::IllegalArgument("E"));
            }
            for i in 0..15 {
                let (t1, d, _) = denoms(i, x);
                e[i] = Y[i] - (x[0] + t1 / d);
            }
            Ok(Md03bfOut::Errors)
        }
        2 => {
            if x.len() < 3 {
                return Err(Error::IllegalArgument("X"));
            }
            if j.nrows() < 15 || j.ncols() < 3 {
                return Err(Error::IllegalArgument("J"));
            }
            for i in 0..15 {
                let (t1, d, t3) = denoms(i, x);
                let t2 = (15 - i) as f64;
                let t4 = d * d;
                j[(i, 0)] = -1.0;
                j[(i, 1)] = t1 * t2 / t4;
                j[(i, 2)] = t1 * t3 / t4;
            }
            Ok(Md03bfOut::Jacobian { nfevl: 0 })
        }
        3 => Ok(Md03bfOut::Sizes { ldj: m, ipar: [m * n, 0, 0, 4 * n + 1, 4 * n] }),
        0 => {
            if e.len() < m {
                return Err(Error::IllegalArgument("E"));
            }
            Ok(Md03bfOut::Norm(e[..m].iter().map(|v| v * v).sum::<f64>().sqrt()))
        }
        _ => Ok(Md03bfOut::Errors),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn errors_jacobian_and_sizes() {
        let x = [1.0, 1.0, 1.0];
        let mut e = [0.0; 15];
        let mut j = Mat::<f64>::zeros(15, 3);
        md03bf(1, 15, 3, &x, &mut e, j.as_mut()).unwrap();
        // i = 1: y1 - (1 + 1/(14 + 1)).
        assert!((e[0] - (0.14 - 1.0 - 1.0 / 15.0)).abs() < 1e-15);
        assert_eq!(md03bf(2, 15, 3, &x, &mut e, j.as_mut()).unwrap(), Md03bfOut::Jacobian { nfevl: 0 });
        // Finite-difference check of the Jacobian.
        let h = 1e-7;
        for k in 0..3 {
            let mut xp = x;
            xp[k] += h;
            let mut ep = [0.0; 15];
            md03bf(1, 15, 3, &xp, &mut ep, j.as_mut()).unwrap();
            for i in 0..15 {
                assert!(((ep[i] - e[i]) / h - j[(i, k)]).abs() < 1e-6);
            }
        }
        assert_eq!(
            md03bf(3, 15, 3, &x, &mut e, j.as_mut()).unwrap(),
            Md03bfOut::Sizes { ldj: 15, ipar: [45, 0, 0, 13, 12] }
        );
        let mut e2 = [3.0, 4.0];
        assert_eq!(md03bf(0, 2, 3, &x, &mut e2, j.as_mut()).unwrap(), Md03bfOut::Norm(5.0));
    }
}
