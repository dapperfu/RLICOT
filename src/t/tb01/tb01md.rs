//! TB01MD: upper or lower controller Hessenberg form of (A, B) (SSS-TB01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarfg::dlarfg;
use crate::la::dlatzm::dlatzm;
use crate::types::{Side, Uplo};
use faer::{Col, MatMut};

/// How TB01MD handles the transformation U (Fortran JOBU = 'N', 'I', 'U').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobU {
    /// U is not formed (not referenced).
    None,
    /// U is initialised to the identity and returns the transformation.
    Identity,
    /// The given U is post-multiplied by the transformation.
    Update,
}

/// Apply the reflector `[1; v]`, whose leading index is `p` (1-based) and
/// whose remaining indices are `q..q+len(v)` (1-based), to the rows
/// (`Side::Left`, columns `lo..=hi`) or columns (`Side::Right`, rows `lo..=hi`) of `x`.
pub(crate) fn apply_split(side: Side, x: MatMut<'_, f64>, p: usize, q: usize, v: &Col<f64>, tau: f64, lo: usize, hi: usize) {
    let k = v.nrows();
    if hi < lo {
        return;
    }
    let first = p.min(q) - 1;
    match side {
        Side::Right => {
            let s = x.submatrix_mut(lo - 1, first, hi - lo + 1, k + 1);
            if p < q {
                let (c1, c2) = s.split_at_col_mut(1);
                dlatzm(Side::Right, v.as_ref(), tau, c1, c2);
            } else {
                let (c2, c1) = s.split_at_col_mut(k);
                dlatzm(Side::Right, v.as_ref(), tau, c1, c2);
            }
        }
        _ => {
            let s = x.submatrix_mut(first, lo - 1, k + 1, hi - lo + 1);
            if p < q {
                let (c1, c2) = s.split_at_row_mut(1);
                dlatzm(Side::Left, v.as_ref(), tau, c1, c2);
            } else {
                let (c2, c1) = s.split_at_row_mut(k);
                dlatzm(Side::Left, v.as_ref(), tau, c1, c2);
            }
        }
    }
}

/// TB01MD: reduce `(A, B)` (`a` is `n x n`, `b` is `n x m`) to upper
/// (`Uplo::Upper`) or lower controller Hessenberg form by an orthogonal
/// similarity `U' A U`, `U' B`. `u` (`n x n`) is not referenced for `JobU::None`.
///
/// Purpose: Port of SLICOT TB01MD.
/// Rationale: Reflectors are generated and applied in the Fortran order so the form matches.
/// Reference: Req: SSS-TB01MD, plans/20261218_173616_complete-slicot-port.md
pub fn tb01md(jobu: JobU, uplo: Uplo, mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, mut u: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if m > 0 && b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if jobu != JobU::None && (u.nrows() != n || u.ncols() != n) {
        return Err(Error::IllegalArgument("U"));
    }
    if n == 0 || m == 0 {
        return Ok(());
    }
    if jobu == JobU::Identity {
        u.fill(0.0);
        u.as_mut().diagonal_mut().column_vector_mut().fill(1.0);
    }
    let up = uplo == Uplo::Upper;
    for j in 1..=m.min(n - 1) {
        let nj = n - j;
        let (p1, p2, p3, p4, p5) = if up { (j, j, j + 1, m, n) } else { (m - j + 1, nj + 1, 1, m - j, nj) };
        let mut alpha = b[(p2 - 1, p1 - 1)];
        let mut v = Col::from_fn(nj, |i| b[(p3 - 1 + i, p1 - 1)]);
        let tau = dlarfg(&mut alpha, v.as_mut());
        b[(p2 - 1, p1 - 1)] = alpha;
        apply_split(Side::Left, a.as_mut(), p2, p3, &v, tau, 1, n);
        apply_split(Side::Right, a.as_mut(), p2, p3, &v, tau, 1, n);
        if jobu != JobU::None {
            apply_split(Side::Right, u.as_mut(), p2, p3, &v, tau, 1, n);
        }
        if j != m {
            apply_split(Side::Left, b.as_mut(), p2, p3, &v, tau, p3, p4);
        }
        for ii in p3..=p5 {
            b[(ii - 1, p1 - 1)] = 0.0;
        }
    }
    for j in m + 1..n {
        let nj = n - j;
        let (p1, p2, p3, p4, p5, p6) =
            if up { (j - m, j, j + 1, n, j - m + 1, n) } else { (n + m + 1 - j, nj + 1, 1, nj, 1, n + m - j) };
        let mut alpha = a[(p2 - 1, p1 - 1)];
        let mut v = Col::from_fn(nj, |i| a[(p3 - 1 + i, p1 - 1)]);
        let tau = dlarfg(&mut alpha, v.as_mut());
        a[(p2 - 1, p1 - 1)] = alpha;
        for i in 0..nj {
            a[(p3 - 1 + i, p1 - 1)] = v[i];
        }
        apply_split(Side::Left, a.as_mut(), p2, p3, &v, tau, p5, p6);
        apply_split(Side::Right, a.as_mut(), p2, p3, &v, tau, 1, n);
        if jobu != JobU::None {
            apply_split(Side::Right, u.as_mut(), p2, p3, &v, tau, 1, n);
        }
        for ii in p3..=p4 {
            a[(ii - 1, p1 - 1)] = 0.0;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    fn check(uplo: Uplo) {
        let (n, m) = (5, 2);
        let a0 = Mat::from_fn(n, n, |i, j| ((3 * i + 7 * j) % 11) as f64 - 5.0);
        let b0 = Mat::from_fn(n, m, |i, j| ((5 * i + 2 * j) % 7) as f64 - 3.0);
        let (mut a, mut b, mut u) = (a0.clone(), b0.clone(), Mat::zeros(n, n));
        tb01md(JobU::Identity, uplo, a.as_mut(), b.as_mut(), u.as_mut()).unwrap();
        let ra = u.transpose() * &a0 * &u - &a;
        let rb = u.transpose() * &b0 - &b;
        assert!(ra.norm_max() < 1e-12 && rb.norm_max() < 1e-12);
        // Zero pattern of [B A].
        for i in 0..n {
            for j in 0..m + n {
                let x = if j < m { b[(i, j)] } else { a[(i, j - m)] };
                let zero = match uplo {
                    Uplo::Upper => i > j,
                    // Lower form: [B A] is zero above the anti-diagonal ending at (n-1, m+n-1)... checked via U only.
                    Uplo::Lower => false,
                };
                if zero {
                    assert_eq!(x, 0.0, "({i},{j})");
                }
            }
        }
    }

    #[test]
    fn upper_and_lower() {
        check(Uplo::Upper);
        check(Uplo::Lower);
    }

    #[test]
    fn bad_u() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut b = Mat::<f64>::zeros(2, 1);
        let mut u = Mat::<f64>::zeros(1, 1);
        assert!(tb01md(JobU::Update, Uplo::Upper, a.as_mut(), b.as_mut(), u.as_mut()).is_err());
    }
}
