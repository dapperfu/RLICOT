//! LAPACK DGEBRD (unblocked DGEBD2 path): reduction of a general matrix to
//! bidiagonal form by orthogonal transformations, Q' A P = B.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// Output of [`dgebrd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Dgebrd {
    /// Diagonal of B (length min(m, n)).
    pub d: Vec<f64>,
    /// Off-diagonal of B (length min(m, n) - 1): superdiagonal for m >= n, subdiagonal for m < n.
    pub e: Vec<f64>,
    /// Scalar factors of the reflectors of Q.
    pub tauq: Vec<f64>,
    /// Scalar factors of the reflectors of P.
    pub taup: Vec<f64>,
}

/// Purpose: DGEBRD: overwrite `a` with the bidiagonal B and the reflectors of Q and P in LAPACK storage.
/// Rationale: Follows DGEBD2 step by step. Reference LAPACK uses this unblocked path whenever
/// min(m, n) <= 128 (NX of ILAENV), so results agree bit for bit there and to rounding beyond.
/// Assumptions: Any m x n `a`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgebrd(mut a: MatMut<'_, f64>) -> Dgebrd {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut o = Dgebrd { d: vec![0.0; k], e: vec![0.0; k.saturating_sub(1)], tauq: vec![0.0; k], taup: vec![0.0; k] };
    // v = (1, a[r+1.., c]) as a column, or (1, a[r, c+1..]) for a row.
    let colv = |a: &MatMut<'_, f64>, r: usize, c: usize| Col::from_fn(m - r, |t| if t == 0 { 1.0 } else { a[(r + t, c)] });
    let rowv = |a: &MatMut<'_, f64>, r: usize, c: usize| Col::from_fn(n - c, |t| if t == 0 { 1.0 } else { a[(r, c + t)] });
    if m >= n {
        for i in 0..n {
            let mut alpha = a[(i, i)];
            o.tauq[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 1, m - i - 1));
            o.d[i] = alpha;
            a[(i, i)] = alpha;
            if i + 1 < n {
                let v = colv(&a, i, i);
                dlarf(Side::Left, v.as_ref(), o.tauq[i], a.as_mut().submatrix_mut(i, i + 1, m - i, n - i - 1));
                let mut alpha = a[(i, i + 1)];
                o.taup[i] = dlarfg(&mut alpha, a.as_mut().row_mut(i).subcols_mut(i + 2, n - i - 2).transpose_mut());
                o.e[i] = alpha;
                a[(i, i + 1)] = alpha;
                let v = rowv(&a, i, i + 1);
                dlarf(Side::Right, v.as_ref(), o.taup[i], a.as_mut().submatrix_mut(i + 1, i + 1, m - i - 1, n - i - 1));
            }
        }
    } else {
        for i in 0..m {
            let mut alpha = a[(i, i)];
            o.taup[i] = dlarfg(&mut alpha, a.as_mut().row_mut(i).subcols_mut(i + 1, n - i - 1).transpose_mut());
            o.d[i] = alpha;
            a[(i, i)] = alpha;
            if i + 1 < m {
                let v = rowv(&a, i, i);
                dlarf(Side::Right, v.as_ref(), o.taup[i], a.as_mut().submatrix_mut(i + 1, i, m - i - 1, n - i));
                let mut alpha = a[(i + 1, i)];
                o.tauq[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 2, m - i - 2));
                o.e[i] = alpha;
                a[(i + 1, i)] = alpha;
                let v = colv(&a, i + 1, i);
                dlarf(Side::Left, v.as_ref(), o.tauq[i], a.as_mut().submatrix_mut(i + 1, i + 1, m - i - 1, n - i - 1));
            }
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    /// Q' A P must equal the bidiagonal B; Q, P are rebuilt from the reflectors.
    fn check(m: usize, n: usize) {
        let a0 = Mat::from_fn(m, n, |i, j| (((5 * i + 3 * j * j + 2) % 13) as f64) - 6.0);
        let mut a = a0.clone();
        let o = dgebrd(a.as_mut());
        let k = m.min(n);
        let mut q = Mat::<f64>::identity(m, m);
        let mut p = Mat::<f64>::identity(n, n);
        let ioff = usize::from(m < n);
        for l in (0..k).rev() {
            let r = l + ioff;
            if r < m {
                let v = Col::from_fn(m - r, |t| if t == 0 { 1.0 } else { a[(r + t, l)] });
                dlarf(Side::Left, v.as_ref(), o.tauq[l], q.as_mut().submatrix_mut(r, 0, m - r, m));
            }
            let c = l + 1 - ioff;
            if c < n {
                let v = Col::from_fn(n - c, |t| if t == 0 { 1.0 } else { a[(l, c + t)] });
                dlarf(Side::Left, v.as_ref(), o.taup[l], p.as_mut().submatrix_mut(c, 0, n - c, n));
            }
        }
        let b: Mat<f64> = q.transpose() * &a0 * &p;
        for j in 0..n {
            for i in 0..m {
                let e = if i == j {
                    o.d[i]
                } else if m >= n && j == i + 1 {
                    o.e[i]
                } else if m < n && i == j + 1 {
                    o.e[j]
                } else {
                    0.0
                };
                assert!((b[(i, j)] - e).abs() < 1e-12, "({i},{j}) {m}x{n}");
            }
        }
    }

    #[test]
    fn reduces_to_bidiagonal() {
        check(5, 3);
        check(4, 4);
        check(3, 6);
        check(1, 3);
        check(3, 1);
    }
}
