//! SB04MW: solve a compactly stored upper Hessenberg system (SSS-SB04MW).
//! Reference: Req: SSS-SB04MW, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// SB04MW: solve the order-`m` upper Hessenberg system stored compactly
/// row-wise in `d` as set by SB04MY: row 1 holds columns 1..=m, row `i > 1`
/// holds columns `i-1..=m`; the `m` right-hand side entries start at
/// `d[m*(m+3)/2]`. `d` needs at least `m*(m+1)/2 + 2*m` elements and is
/// overwritten.
///
/// Gaussian elimination with partial pivoting; rows are not moved, only
/// their indices. Returns IPR (0-based indices into `d`, length `2*m`):
/// component `i` of the solution is `d[ipr[i]]`.
/// A singular matrix gives `Error::Computation` with INFO = 1.
pub fn sb04mw(m: usize, d: &mut [f64]) -> Result<Vec<usize>> {
    if d.len() < m * (m + 1) / 2 + 2 * m {
        return Err(Error::IllegalArgument("D"));
    }
    if m == 0 {
        return Ok(Vec::new());
    }
    let singular = Error::Computation { info: 1, reason: "singular matrix" };
    // 1-based port of the Fortran indexing.
    let mut ipr = vec![0usize; 2 * m + 1];
    macro_rules! dd {
        ($k:expr) => {
            d[$k - 1]
        };
    }
    let m2 = m + m;
    let mut iprm = (m * (m + 3)) / 2;
    let mut len = m;
    let mut i1 = 1;
    for i in 1..=m {
        iprm += 1;
        ipr[m + i] = i1;
        ipr[i] = iprm;
        i1 += len;
        if i > 1 {
            len -= 1;
        }
    }
    let m1 = m - 1;
    // Reduce to upper triangular form.
    for i in 1..=m1 {
        let i1 = i + 1;
        let mpi = m + i;
        let mut iprm = ipr[mpi];
        let mut iprm1 = ipr[mpi + 1];
        let mut d1 = dd!(iprm);
        let d2 = dd!(iprm1);
        if d1.abs() <= d2.abs() {
            ipr[mpi] = iprm1;
            std::mem::swap(&mut iprm, &mut iprm1);
            ipr.swap(i, i1);
            d1 = d2;
        }
        if d1 == 0.0 {
            return Err(singular);
        }
        let mult = -dd!(iprm1) / d1;
        iprm1 += 1;
        ipr[mpi + 1] = iprm1;
        // Annihilate the subdiagonal element of the matrix.
        dd!(ipr[i1]) += mult * dd!(ipr[i]);
        for k in 0..m - i {
            dd!(iprm1 + k) += mult * dd!(iprm + 1 + k);
        }
    }
    if dd!(ipr[m2]) == 0.0 {
        return Err(singular);
    }
    // Back substitution.
    dd!(ipr[m]) /= dd!(ipr[m2]);
    for i in (1..=m1).rev() {
        let iprm = ipr[m + i];
        let mut s = 0.0;
        for k in i + 1..=m {
            s += dd!(ipr[k]) * dd!(iprm + k - i);
        }
        dd!(ipr[i]) = (dd!(ipr[i]) - s) / dd!(iprm);
    }
    Ok(ipr[1..].iter().map(|&k| k - 1).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_hessenberg_system() {
        let m = 5;
        let mut a = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in i.saturating_sub(1)..m {
                a[i][j] = ((5 * i + 3 * j) % 7) as f64 - 3.0 + if i == j { 0.25 } else { 0.0 };
            }
        }
        let x: Vec<f64> = (0..m).map(|i| 1.5 - i as f64).collect();
        let b: Vec<f64> = (0..m).map(|i| (0..m).map(|j| a[i][j] * x[j]).sum()).collect();
        let mut d = Vec::new();
        for (i, row) in a.iter().enumerate() {
            d.extend_from_slice(&row[i.saturating_sub(1)..]);
        }
        d.resize(m * (m + 3) / 2, f64::NAN);
        d.extend_from_slice(&b);
        let ipr = sb04mw(m, &mut d).unwrap();
        assert_eq!(ipr.len(), 2 * m);
        for i in 0..m {
            assert!((d[ipr[i]] - x[i]).abs() < 1e-12, "{i}");
        }
    }

    #[test]
    fn singular_and_trivial() {
        // [[1, 2], [1, 2]] is singular.
        let mut d = vec![1.0, 2.0, 1.0, 2.0, 0.0, 1.0, 1.0];
        assert!(matches!(sb04mw(2, &mut d), Err(Error::Computation { info: 1, .. })));
        let mut d = vec![4.0, 0.0, 2.0];
        let ipr = sb04mw(1, &mut d).unwrap();
        assert_eq!(d[ipr[0]], 0.5);
        assert!(sb04mw(0, &mut []).unwrap().is_empty());
    }
}
