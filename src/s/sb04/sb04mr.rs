//! SB04MR: solve a compactly stored system with two subdiagonals (SSS-SB04MR).
//! Reference: Req: SSS-SB04MR, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// SB04MR: solve the order-`m` linear system whose coefficient matrix has
/// zeros below the second subdiagonal, stored compactly row-wise in `d` as
/// set by SB04MU: rows 1..=3 hold columns 1..=m, row `i > 3` holds columns
/// `i-2..=m`; the `m` right-hand side entries start at `d[m*(m+5)/2]`. `d` needs at
/// least `m*(m+1)/2 + 3*m` elements and is overwritten.
///
/// Gaussian elimination with partial pivoting; rows are not moved, only
/// their indices. Returns IPR (0-based indices into `d`, length `2*m`):
/// component `i` of the solution is `d[ipr[i]]`.
/// A singular matrix gives `Error::Computation` with INFO = 1.
pub fn sb04mr(m: usize, d: &mut [f64]) -> Result<Vec<usize>> {
    if d.len() < m * (m + 1) / 2 + 3 * m {
        return Err(Error::IllegalArgument("D"));
    }
    let singular = Error::Computation { info: 1, reason: "singular matrix" };
    // 1-based port of the Fortran indexing.
    let mut ipr = vec![0usize; 2 * m + 1];
    macro_rules! dd {
        ($k:expr) => {
            d[$k - 1]
        };
    }
    let mut mpi = m;
    let mut iprm = (m * (m + 5)) / 2;
    let mut m1 = m;
    let mut i1 = 1;
    for i in 1..=m {
        mpi += 1;
        iprm += 1;
        ipr[mpi] = i1;
        ipr[i] = iprm;
        i1 += m1;
        if i >= 3 {
            m1 -= 1;
        }
    }
    if m == 0 {
        return Ok(Vec::new());
    }
    let m1 = m - 1;
    let mut mpi1 = m + 1;
    // Reduce to upper triangular form.
    for i in 1..=m1 {
        let mpi = mpi1;
        mpi1 += 1;
        let mut iprm = ipr[mpi];
        let mut d1 = dd!(iprm);
        let i1 = if i == m1 { 1 } else { 2 };
        let mpi2 = mpi + i1;
        let mut l = 0;
        let mut dmax = d1.abs();
        for j in mpi1..=mpi2 {
            let d2 = dd!(ipr[j]);
            if d2.abs() > dmax {
                dmax = d2.abs();
                d1 = d2;
                l = j - mpi;
            }
        }
        if dmax == 0.0 {
            return Err(singular);
        }
        if l > 0 {
            let k = iprm;
            let j = mpi + l;
            iprm = ipr[j];
            ipr[j] = k;
            ipr[mpi] = iprm;
            ipr.swap(i, i + l);
        }
        iprm += 1;
        // Annihilate the subdiagonal elements of the matrix.
        let mut i2 = i;
        let d3 = dd!(ipr[i]);
        for j in mpi1..=mpi2 {
            i2 += 1;
            let iprm1 = ipr[j];
            let mult = -dd!(iprm1) / d1;
            dd!(ipr[i2]) += mult * d3;
            for k in 0..m - i {
                dd!(iprm1 + 1 + k) += mult * dd!(iprm + k);
            }
        }
        ipr[mpi1] += 1;
        if i != m1 {
            ipr[mpi2] += 1;
        }
    }
    let mut mpi = m + m;
    let iprm = ipr[mpi];
    if dd!(iprm) == 0.0 {
        return Err(singular);
    }
    // Back substitution.
    dd!(ipr[m]) /= dd!(iprm);
    for i in (1..=m1).rev() {
        mpi -= 1;
        let iprm = ipr[mpi];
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

    /// Pack a matrix with two subdiagonals and a rhs in the SB04MU layout.
    fn pack(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
        let m = b.len();
        let mut d = Vec::new();
        for (i, row) in a.iter().enumerate() {
            d.extend_from_slice(&row[i.saturating_sub(2)..]);
        }
        // The rhs starts after m*(m+5)/2 coefficient slots.
        d.resize(m * (m + 5) / 2, f64::NAN);
        d.extend_from_slice(b);
        assert_eq!(d.len(), m * (m + 1) / 2 + 3 * m);
        d
    }

    #[test]
    fn solves_banded_system() {
        let m = 6;
        let mut a = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in i.saturating_sub(2)..m {
                a[i][j] = ((3 * i + 7 * j) % 11) as f64 - 5.0 + if i == j { 0.5 } else { 0.0 };
            }
        }
        let x: Vec<f64> = (0..m).map(|i| i as f64 - 2.5).collect();
        let b: Vec<f64> = (0..m).map(|i| (0..m).map(|j| a[i][j] * x[j]).sum()).collect();
        let mut d = pack(&a, &b);
        let ipr = sb04mr(m, &mut d).unwrap();
        assert_eq!(ipr.len(), 2 * m);
        for i in 0..m {
            assert!((d[ipr[i]] - x[i]).abs() < 1e-12, "{i}");
        }
    }

    #[test]
    fn singular_and_trivial() {
        let mut d = vec![0.0; 1 + 3];
        assert!(matches!(sb04mr(1, &mut d), Err(Error::Computation { info: 1, .. })));
        let mut d = vec![2.0, 0.0, 0.0, 4.0];
        let ipr = sb04mr(1, &mut d).unwrap();
        assert_eq!(d[ipr[0]], 2.0);
        assert!(sb04mr(0, &mut []).unwrap().is_empty());
        assert!(sb04mr(2, &mut [0.0; 3]).is_err());
    }
}
