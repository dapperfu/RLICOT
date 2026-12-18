//! DGEQPF: QR factorization with column pivoting (reference LAPACK, Level 2).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dnrm2::dnrm2;
use crate::la::idamax::idamax;
use crate::la::level1::dswap;
use crate::types::Side;
use faer::{Col, MatMut};

/// Applies the reflector stored in column `i` of `a` (rows `i..`, unit
/// leading element implied) from the left to columns `cols` of `a`.
fn apply(mut a: MatMut<'_, f64>, i: usize, tau: f64, c0: usize) {
    let m = a.nrows();
    let n = a.ncols();
    if c0 >= n || tau == 0.0 {
        return;
    }
    let mut v = Col::<f64>::zeros(m - i);
    v[0] = 1.0;
    for k in 1..m - i {
        v[k] = a[(i + k, i)];
    }
    dlarf(Side::Left, v.as_ref(), tau, a.submatrix_mut(i, c0, m - i, n - c0));
}

/// DGEQPF: `A P = Q R`. Columns with `initial[j] == true` are moved to the
/// front and factored first without pivoting; the remaining free columns
/// are pivoted by largest updated norm. On exit `a` holds `R` in its upper
/// triangle and the Householder vectors below it. Returns `(jpvt, tau)`:
/// `jpvt[i] = k` (zero-based) means column `i` of `A P` was column `k` of `A`.
/// `initial` must have length `a.ncols()`.
pub fn dgeqpf(mut a: MatMut<'_, f64>, initial: &[bool]) -> (Vec<usize>, Vec<f64>) {
    let m = a.nrows();
    let n = a.ncols();
    assert_eq!(initial.len(), n);
    let mn = m.min(n);
    let mut tau = vec![0.0; mn];
    let mut jpvt: Vec<usize> = (0..n).collect();
    // Move initial columns to the front.
    let mut itemp = 0;
    for i in 0..n {
        if initial[i] {
            if i != itemp {
                let (x, y) = a.as_mut().two_cols_mut(i, itemp);
                dswap(x, y);
                jpvt[i] = jpvt[itemp];
                jpvt[itemp] = i;
            }
            itemp += 1;
        }
    }
    // Factor the initial columns (DGEQR2) and update the rest (DORM2R).
    let ma = itemp.min(m);
    for i in 0..ma {
        let (mut alpha, x) = {
            let col = a.as_mut().col_mut(i);
            let (top, bottom) = col.subrows_mut(i, m - i).split_at_row_mut(1);
            (top, bottom)
        };
        tau[i] = dlarfg(&mut alpha[0], x);
        apply(a.as_mut(), i, tau[i], i + 1);
    }
    if itemp >= mn {
        return (jpvt, tau);
    }
    let mut work = vec![0.0; 2 * n];
    for i in itemp..n {
        work[i] = dnrm2(a.as_ref().col(i).subrows(itemp, m - itemp));
        work[n + i] = work[i];
    }
    for i in itemp..mn {
        let w = Col::<f64>::from_fn(n - i, |k| work[i + k]);
        let pvt = i + idamax(w.as_ref());
        if pvt != i {
            let (x, y) = a.as_mut().two_cols_mut(pvt, i);
            dswap(x, y);
            jpvt.swap(pvt, i);
            work[pvt] = work[i];
            work[n + pvt] = work[n + i];
        }
        {
            let col = a.as_mut().col_mut(i);
            let (mut alpha, x) = col.subrows_mut(i, m - i).split_at_row_mut(1);
            tau[i] = dlarfg(&mut alpha[0], x);
        }
        apply(a.as_mut(), i, tau[i], i + 1);
        for j in i + 1..n {
            if work[j] != 0.0 {
                let mut temp = 1.0 - (a[(i, j)].abs() / work[j]).powi(2);
                temp = temp.max(0.0);
                let temp2 = 1.0 + 0.05 * temp * (work[j] / work[n + j]).powi(2);
                if temp2 == 1.0 {
                    if m - i - 1 > 0 {
                        work[j] = dnrm2(a.as_ref().col(j).subrows(i + 1, m - i - 1));
                        work[n + j] = work[j];
                    } else {
                        work[j] = 0.0;
                        work[n + j] = 0.0;
                    }
                } else {
                    work[j] *= temp.sqrt();
                }
            }
        }
    }
    (jpvt, tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    /// Rebuilds Q R from the factored form and compares it with A P.
    fn check(a0: &Mat<f64>, initial: &[bool]) -> Vec<usize> {
        let (m, n) = (a0.nrows(), a0.ncols());
        let mut a = a0.clone();
        let (jpvt, tau) = dgeqpf(a.as_mut(), initial);
        let mut qr = Mat::<f64>::from_fn(m, n, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        for i in (0..m.min(n)).rev() {
            let mut v = Col::<f64>::zeros(m - i);
            v[0] = 1.0;
            for k in 1..m - i {
                v[k] = a[(i + k, i)];
            }
            dlarf(Side::Left, v.as_ref(), tau[i], qr.as_mut().submatrix_mut(i, 0, m - i, n));
        }
        for j in 0..n {
            for i in 0..m {
                assert!((qr[(i, j)] - a0[(i, jpvt[j])]).abs() < 1e-12);
            }
        }
        for i in 1..m.min(n) {
            assert!(a[(i, i)].abs() <= a[(i - 1, i - 1)].abs() + 1e-12 || initial.iter().any(|&b| b));
        }
        jpvt
    }

    #[test]
    fn pivoted_qr() {
        let a = mat![[1.0, 2.0, 6.0], [-2.0, -1.0, -1.0], [5.0, 5.0, 1.0], [4.0, 8.0, 4.0]];
        let p = check(&a, &[false; 3]);
        assert_eq!(p[0], 1);
        let p = check(&a, &[false, false, true]);
        assert_eq!(p[0], 2);
    }
}
