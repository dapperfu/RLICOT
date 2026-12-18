//! SB04QR: solve a compactly stored linear system with zeros below the third subdiagonal (SSS-SB04QR).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// SB04QR: solve the order-`m` system (`m` even) whose coefficient matrix
/// has zeros below the third subdiagonal and on the third subdiagonal in
/// even columns, stored compactly row-wise in the first `m*m/2 + 3*m`
/// entries of `d`, with the right-hand side in the next `m` entries (the
/// layout set by SB04QU). Gaussian elimination with partial pivoting is
/// used; rows are not moved, only their indices are interchanged.
///
/// Returns `ipr` (0-based): component `i` of the solution is `d[ipr[i]]`.
/// `d` is overwritten. A singular matrix gives `Error::Computation` (INFO = 1).
pub fn sb04qr(m: usize, d: &mut [f64]) -> Result<Vec<usize>> {
    if m % 2 != 0 {
        return Err(Error::IllegalArgument("M"));
    }
    if d.len() < m * m / 2 + 4 * m {
        return Err(Error::IllegalArgument("D"));
    }
    if m == 0 {
        return Ok(Vec::new());
    }
    let singular = Err(Error::Computation { info: 1, reason: "singular matrix encountered" });
    // 1-based views of the Fortran arrays D and IPR.
    let mut ipr = vec![0usize; 2 * m + 1];
    macro_rules! dd {
        ($i:expr) => {
            d[$i - 1]
        };
    }
    let i2 = m * m / 2 + 3 * m;
    let mut mpi = m;
    let mut iprm = i2;
    let mut m1 = m;
    let mut i1 = 1;
    for i in 1..=m {
        mpi += 1;
        iprm += 1;
        ipr[mpi] = i1;
        ipr[i] = iprm;
        i1 += m1;
        if i >= 4 && i % 2 == 0 {
            m1 -= 2;
        }
    }
    // Reduce to upper triangular form.
    let m1 = m - 1;
    let mut mpi1 = m + 1;
    for i in 1..=m1 {
        let mpi = mpi1;
        mpi1 += 1;
        let mut iprm = ipr[mpi];
        let mut d1 = dd!(iprm);
        let i1 = if i == m1 { 1 } else if i % 2 == 0 { 2 } else { 3 };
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
            return singular;
        }
        if l > 0 {
            // Permute the row indices.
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
            let f = -dd!(iprm1) / d1;
            dd!(ipr[i2]) += f * d3;
            for k in 0..m - i {
                let v = d[iprm - 1 + k];
                d[iprm1 + k] += f * v;
            }
            ipr[j] += 1;
        }
    }
    // Back substitution.
    let mut mpi = m + m;
    let iprm = ipr[mpi];
    if dd!(iprm) == 0.0 {
        return singular;
    }
    dd!(ipr[m]) /= dd!(iprm);
    for i in (1..=m1).rev() {
        mpi -= 1;
        let iprm = ipr[mpi];
        let mut s = 0.0;
        for (t, k) in (i + 1..=m).enumerate() {
            s += dd!(ipr[k]) * d[iprm + t];
        }
        dd!(ipr[i]) = (dd!(ipr[i]) - s) / dd!(iprm);
    }
    Ok(ipr[1..=m].iter().map(|&p| p - 1).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack a dense matrix into the SB04QU layout: row i (1-based) starts at
    /// its first possibly nonzero column, rows 1..=4 hold all m columns and
    /// the length shrinks by 2 after every even row from 4 on.
    fn pack(a: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
        let m = a.len();
        let mut d = vec![0.0; m * m / 2 + 4 * m];
        let mut pos = 0;
        let mut len = m;
        for i in 1..=m {
            let first = m - len;
            for j in 0..len {
                d[pos + j] = a[i - 1][first + j];
            }
            pos += len;
            if i >= 4 && i % 2 == 0 {
                len -= 2;
            }
        }
        let base = m * m / 2 + 3 * m;
        d[base..base + m].copy_from_slice(rhs);
        d
    }

    #[test]
    fn solves_structured_system() {
        let m = 6;
        // Build a matrix with the documented zero pattern.
        let mut a = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in 0..m {
                let below = i as i64 - j as i64;
                let allowed = below <= 2 || (below == 3 && (j + 1) % 2 == 1);
                if allowed {
                    a[i][j] = ((i * 7 + j * 3) % 11) as f64 - 5.0 + if i == j { 9.0 } else { 0.0 };
                }
            }
        }
        // Check the packing keeps every nonzero.
        let mut len = m;
        for i in 1..=m {
            for j in 0..m - len {
                assert_eq!(a[i - 1][j], 0.0);
            }
            if i >= 4 && i % 2 == 0 {
                len -= 2;
            }
        }
        let xs: Vec<f64> = (0..m).map(|i| i as f64 - 2.5).collect();
        let rhs: Vec<f64> = (0..m).map(|i| (0..m).map(|j| a[i][j] * xs[j]).sum()).collect();
        let mut d = pack(&a, &rhs);
        let ipr = sb04qr(m, &mut d).unwrap();
        for i in 0..m {
            assert!((d[ipr[i]] - xs[i]).abs() < 1e-12, "{i}");
        }
    }

    #[test]
    fn singular_and_args() {
        let mut d = vec![0.0; 2 + 8];
        assert!(matches!(sb04qr(2, &mut d), Err(Error::Computation { info: 1, .. })));
        assert_eq!(sb04qr(3, &mut d), Err(Error::IllegalArgument("M")));
        assert_eq!(sb04qr(0, &mut []), Ok(vec![]));
    }
}
