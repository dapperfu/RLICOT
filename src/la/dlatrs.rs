//! DLATRS: triangular solve with scaling to prevent overflow.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::idamax::idamax;
use crate::types::{Diag, Trans, Uplo};
use faer::MatRef;

/// DLATRS: solve `op(A) x = s b` for triangular n-by-n `a` (only the `uplo`
/// triangle is read), `x` holding `b` on entry and the solution on return;
/// returns the scale `s` (0 <= s <= 1), `s = 0` meaning `A` is singular and
/// `x` a null vector. The column norms CNORM are computed (NORMIN = 'N').
pub fn dlatrs(uplo: Uplo, trans: Trans, diag: Diag, a: MatRef<'_, f64>, x: &mut [f64]) -> f64 {
    let n = a.nrows();
    assert!(a.ncols() == n && x.len() == n);
    let mut scale = 1.0;
    if n == 0 {
        return scale;
    }
    let upper = uplo == Uplo::Upper;
    let notran = trans == Trans::No;
    let nounit = diag == Diag::NonUnit;
    let smlnum = SAFE_MIN / PRECISION;
    let bignum = 1.0 / smlnum;
    let offdiag = |j: usize| -> std::ops::Range<usize> { if upper { 0..j } else { j + 1..n } };
    let mut cnorm: Vec<f64> = (0..n).map(|j| offdiag(j).map(|i| a[(i, j)].abs()).sum()).collect();
    let tmax = cnorm[idamax(faer::ColRef::from_slice(&cnorm))];
    let tscal = if tmax <= bignum { 1.0 } else { 1.0 / (smlnum * tmax) };
    if tscal != 1.0 {
        cnorm.iter_mut().for_each(|c| *c *= tscal);
    }
    let mut xmax = x[idamax(faer::ColRef::from_slice(x))].abs();
    let mut xbnd = xmax;
    let fwd = if notran { !upper } else { upper };
    let order: Vec<usize> = if fwd { (0..n).collect() } else { (0..n).rev().collect() };

    // Bound on the growth of the solution.
    let mut grow;
    if tscal != 1.0 {
        grow = 0.0;
    } else if notran && nounit {
        grow = 1.0 / xbnd.max(smlnum);
        xbnd = grow;
        let mut early = false;
        for &j in &order {
            if grow <= smlnum {
                early = true;
                break;
            }
            let tjj = a[(j, j)].abs();
            xbnd = xbnd.min(tjj.min(1.0) * grow);
            if tjj + cnorm[j] >= smlnum {
                grow *= tjj / (tjj + cnorm[j]);
            } else {
                grow = 0.0;
            }
        }
        if !early {
            grow = xbnd;
        }
    } else if nounit {
        grow = 1.0 / xbnd.max(smlnum);
        xbnd = grow;
        let mut early = false;
        for &j in &order {
            if grow <= smlnum {
                early = true;
                break;
            }
            let xj = 1.0 + cnorm[j];
            grow = grow.min(xbnd / xj);
            let tjj = a[(j, j)].abs();
            if xj > tjj {
                xbnd *= tjj / xj;
            }
        }
        if !early {
            grow = grow.min(xbnd);
        }
    } else {
        grow = 1.0f64.min(1.0 / xbnd.max(smlnum));
        for &j in &order {
            if grow <= smlnum {
                break;
            }
            grow /= 1.0 + cnorm[j];
        }
    }

    let scal_x = |x: &mut [f64], r: f64| x.iter_mut().for_each(|v| *v *= r);
    if grow * tscal > smlnum {
        // DTRSV path: no scaling needed.
        for &j in &order {
            if notran {
                if nounit {
                    x[j] /= a[(j, j)];
                }
                let xj = x[j];
                for i in offdiag(j) {
                    x[i] -= xj * a[(i, j)];
                }
            } else {
                let s: f64 = offdiag(j).map(|i| a[(i, j)] * x[i]).sum();
                x[j] -= s;
                if nounit {
                    x[j] /= a[(j, j)];
                }
            }
        }
        return scale;
    }
    if xmax > bignum {
        scale = bignum / xmax;
        scal_x(x, scale);
        xmax = bignum;
    }
    // x(j) / tjjs with protection against overflow; returns |x(j)|.
    let divide = |x: &mut [f64], j: usize, scale: &mut f64, xmax: &mut f64, cnj: Option<f64>| -> f64 {
        let tjjs = if nounit { a[(j, j)] * tscal } else { tscal };
        let mut xj = x[j].abs();
        if !nounit && tscal == 1.0 {
            return xj;
        }
        let tjj = tjjs.abs();
        if tjj > smlnum {
            if tjj < 1.0 && xj > tjj * bignum {
                let rec = 1.0 / xj;
                x.iter_mut().for_each(|v| *v *= rec);
                *scale *= rec;
                *xmax *= rec;
            }
            x[j] /= tjjs;
            xj = x[j].abs();
        } else if tjj > 0.0 {
            if xj > tjj * bignum {
                let mut rec = (tjj * bignum) / xj;
                if let Some(c) = cnj {
                    if c > 1.0 {
                        rec /= c;
                    }
                }
                x.iter_mut().for_each(|v| *v *= rec);
                *scale *= rec;
                *xmax *= rec;
            }
            x[j] /= tjjs;
            xj = x[j].abs();
        } else {
            x.iter_mut().for_each(|v| *v = 0.0);
            x[j] = 1.0;
            xj = 1.0;
            *scale = 0.0;
            *xmax = 0.0;
        }
        xj
    };
    if notran {
        for &j in &order {
            let xj = divide(x, j, &mut scale, &mut xmax, Some(cnorm[j]));
            if xj > 1.0 {
                let rec = 1.0 / xj;
                if cnorm[j] > (bignum - xmax) * rec {
                    let rec = rec * 0.5;
                    scal_x(x, rec);
                    scale *= rec;
                }
            } else if xj * cnorm[j] > bignum - xmax {
                scal_x(x, 0.5);
                scale *= 0.5;
            }
            let r = offdiag(j);
            if !r.is_empty() {
                let c = -x[j] * tscal;
                for i in r.clone() {
                    x[i] += c * a[(i, j)];
                }
                let sub = &x[r.start..r.end];
                xmax = sub[idamax(faer::ColRef::from_slice(sub))].abs();
            }
        }
    } else {
        for &j in &order {
            let xj = x[j].abs();
            let mut uscal = tscal;
            let mut rec = 1.0 / xmax.max(1.0);
            let tjjs = if nounit { a[(j, j)] * tscal } else { tscal };
            if cnorm[j] > (bignum - xj) * rec {
                rec *= 0.5;
                let tjj = tjjs.abs();
                if tjj > 1.0 {
                    rec = 1.0f64.min(rec * tjj);
                    uscal /= tjjs;
                }
                if rec < 1.0 {
                    scal_x(x, rec);
                    scale *= rec;
                    xmax *= rec;
                }
            }
            let sumj: f64 = if uscal == 1.0 {
                offdiag(j).map(|i| a[(i, j)] * x[i]).sum()
            } else {
                offdiag(j).map(|i| a[(i, j)] * uscal * x[i]).sum()
            };
            if uscal == tscal {
                x[j] -= sumj;
                divide(x, j, &mut scale, &mut xmax, None);
            } else {
                x[j] = x[j] / tjjs - sumj;
            }
            xmax = xmax.max(x[j].abs());
        }
    }
    scale / tscal
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::level3::triangle;
    use faer::mat;

    #[test]
    fn solves_all_modes() {
        let a = mat![[2.0, 1.0, -1.0], [0.5, 3.0, 2.0], [1.0, -2.0, 4.0]];
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for trans in [Trans::No, Trans::Yes] {
                for diag in [Diag::NonUnit, Diag::Unit] {
                    let t = triangle(uplo, diag, a.as_ref());
                    let t = if trans == Trans::Yes { t.transpose().to_owned() } else { t };
                    let b = [1.0, -2.0, 0.5];
                    let mut x = b;
                    let s = dlatrs(uplo, trans, diag, a.as_ref(), &mut x);
                    assert_eq!(s, 1.0);
                    for i in 0..3 {
                        let r: f64 = (0..3).map(|k| t[(i, k)] * x[k]).sum();
                        assert!((r - b[i]).abs() < 1e-14);
                    }
                }
            }
        }
    }

    #[test]
    fn singular_scales() {
        let a = mat![[1.0, 1.0], [0.0, 0.0]];
        let mut x = [1.0, 1.0];
        let s = dlatrs(Uplo::Upper, Trans::No, Diag::NonUnit, a.as_ref(), &mut x);
        assert_eq!(s, 0.0);
        assert_eq!(x, [-1.0, 1.0]);
    }
}
