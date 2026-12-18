//! SB09MD: closeness of two multivariable sequences (SSS-SB09MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use faer::{Mat, MatRef};

/// SB09MD: compare the sequences M1(k), M2(k), k = 1..n, each NC-by-NB,
/// stored side by side in `h1` and `h2` (M(k) in columns (k-1)*nb..k*nb).
///
/// Returns `(ss, se, pre)`: the sum of squares of M1, the quadratic error
/// sum of (M2 - M1) and the percentage relative error 100*sqrt(se/ss).
/// Terms not above TOLER = max(tol, eps) are skipped; an entry above 1/TOLER
/// sets SS = SE = 1/TOLER and PRE = 1; PRE = 100 when SS <= TOLER.
pub fn sb09md(
    n: usize,
    nb: usize,
    h1: MatRef<'_, f64>,
    h2: MatRef<'_, f64>,
    tol: f64,
) -> Result<(Mat<f64>, Mat<f64>, Mat<f64>)> {
    let nc = h1.nrows();
    if h1.ncols() < n * nb {
        return Err(Error::IllegalArgument("H1"));
    }
    if h2.nrows() != nc || h2.ncols() < n * nb {
        return Err(Error::IllegalArgument("H2"));
    }
    let mut ss = Mat::<f64>::zeros(nc, nb);
    let mut se = Mat::<f64>::zeros(nc, nb);
    let mut pre = Mat::<f64>::zeros(nc, nb);
    if n == 0 || nc == 0 || nb == 0 {
        return Ok((ss, se, pre));
    }
    let toler = tol.max(EPS);
    let epso = 1.0 / toler;
    for j in 0..nb {
        for i in 0..nc {
            let (mut sse, mut sss) = (0.0, 0.0);
            let mut noflow = true;
            for k in 0..n {
                let var = h1[(i, k * nb + j)];
                let vare = h2[(i, k * nb + j)] - var;
                if var.abs() > epso || vare.abs() > epso {
                    se[(i, j)] = epso;
                    ss[(i, j)] = epso;
                    pre[(i, j)] = 1.0;
                    noflow = false;
                    break;
                }
                if vare.abs() > toler {
                    sse += vare * vare;
                }
                if var.abs() > toler {
                    sss += var * var;
                }
            }
            if noflow {
                se[(i, j)] = sse;
                ss[(i, j)] = sss;
                pre[(i, j)] = if sss > toler { (sse / sss).sqrt() * 100.0 } else { 100.0 };
            }
        }
    }
    Ok((ss, se, pre))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn small_and_overflow() {
        let h1 = mat![[3.0, 4.0]];
        let h2 = mat![[3.0, 5.0]];
        let (ss, se, pre) = sb09md(2, 1, h1.as_ref(), h2.as_ref(), 0.0).unwrap();
        assert_eq!((ss[(0, 0)], se[(0, 0)]), (25.0, 1.0));
        assert!((pre[(0, 0)] - 20.0).abs() < 1e-12);
        let (ss, se, pre) = sb09md(2, 1, h1.as_ref(), h2.as_ref(), 0.5).unwrap();
        assert_eq!((ss[(0, 0)], se[(0, 0)], pre[(0, 0)]), (2.0, 2.0, 1.0));
        assert!(sb09md(3, 1, h1.as_ref(), h2.as_ref(), 0.0).is_err());
    }
}
