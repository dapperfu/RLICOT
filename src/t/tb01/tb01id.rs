//! TB01ID: balance the system matrix of a state-space triple (SSS-TB01ID).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::simd::{mat_col, scal, with_mat_col};
use faer::{MatMut, MatRef};

/// Which matrices take part in balancing (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalanceJob {
    /// 'A': S = [A B; C 0].
    All,
    /// 'B': S = [A B].
    B,
    /// 'C': S = [A; C].
    C,
    /// 'N': S = A.
    None,
}

const SCLFAC: f64 = 10.0;
const FACTOR: f64 = 0.95;
const MAXR: f64 = 10.0;

// Reference: plans/20261219_184953_simd-vectorization.md
/// Sum of absolute values in eight interleaved lanes (reorders the sum).
fn asum(x: &[f64]) -> f64 {
    let mut acc = [0.0; 8];
    let mut chunks = x.chunks_exact(8);
    for c in &mut chunks {
        for k in 0..8 {
            acc[k] += c[k].abs();
        }
    }
    let t: f64 = chunks.remainder().iter().map(|v| v.abs()).sum();
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + t
}

/// Largest absolute value in a slice (exact in any order).
fn amax_slice(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn asum_col(a: MatRef<'_, f64>, j: usize) -> f64 {
    asum(&mat_col(a, j))
}

fn asum_row(a: MatRef<'_, f64>, i: usize) -> f64 {
    (0..a.ncols()).map(|j| a[(i, j)].abs()).sum()
}

/// Largest absolute value, as `|x(IDAMAX)|`.
fn amax(it: impl Iterator<Item = f64>) -> f64 {
    it.fold(0.0, |m, v| if v.abs() > m { v.abs() } else { m })
}

/// TB01ID: balance `S = [A B; C 0]` (or the part selected by `job`) by a
/// diagonal similarity `inv(D)*A*D`, `inv(D)*B`, `C*D`.
///
/// `a` is `n x n`, `b` is `n x m` (any shape with no columns when `m = 0`),
/// `c` is `p x n` (any shape with no rows when `p = 0`). `maxred` is the
/// maximum allowed norm reduction (`<= 0` means 10; otherwise it must be
/// `>= 1`). B and C are scaled whenever they are nonempty, regardless of
/// `job`. Returns `(scale, maxred)`: `scale[j] = D(j)`, and the ratio of the
/// 1-norms of the given and balanced S (the input `maxred` is returned
/// unchanged when `n = 0` or S is zero).
pub fn tb01id(
    job: BalanceJob,
    maxred: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<(Vec<f64>, f64)> {
    let withb = matches!(job, BalanceJob::All | BalanceJob::B);
    let withc = matches!(job, BalanceJob::All | BalanceJob::C);
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if maxred > 0.0 && maxred < 1.0 {
        return Err(Error::IllegalArgument("MAXRED"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if m > 0 && b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if p > 0 && c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let mut scale = vec![1.0; n];
    if n == 0 {
        return Ok((scale, maxred));
    }
    let snorm_of = |a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>| {
        let mut s: f64 = 0.0;
        for j in 0..n {
            let mut co = asum_col(a, j);
            if withc && p > 0 {
                co += asum_col(c, j);
            }
            s = s.max(co);
        }
        if withb {
            for j in 0..m {
                s = s.max(asum_col(b, j));
            }
        }
        s
    };
    let snorm = snorm_of(a.as_ref(), b.as_ref(), c.as_ref());
    if snorm == 0.0 {
        return Ok((scale, maxred));
    }

    let sfmin1 = SAFE_MIN / PRECISION;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1.0 / sfmin2;
    let sred = if maxred <= 0.0 { MAXR } else { maxred };
    let maxnrm = (snorm / sred).max(sfmin1);

    loop {
        let mut noconv = false;
        for i in 0..n {
            let acol = mat_col(a.as_ref(), i);
            let mut co = asum(&acol[..i]) + asum(&acol[i + 1..]);
            let mut ro = 0.0;
            for j in 0..n {
                if j != i {
                    ro += a[(i, j)].abs();
                }
            }
            let mut ca = amax_slice(&acol);
            drop(acol);
            let mut ra = amax((0..n).map(|k| a[(i, k)]));
            if withc && p > 0 {
                co += asum_col(c.as_ref(), i);
                ca = ca.max(amax_slice(&mat_col(c.as_ref(), i)));
            }
            if withb && m > 0 {
                ro += asum_row(b.as_ref(), i);
                ra = ra.max(amax((0..m).map(|k| b[(i, k)])));
            }

            // Special case of zero CO and/or RO.
            if co == 0.0 && ro == 0.0 {
                continue;
            }
            if co == 0.0 {
                if ro <= maxnrm {
                    continue;
                }
                co = maxnrm;
            }
            if ro == 0.0 {
                if co <= maxnrm {
                    continue;
                }
                ro = maxnrm;
            }

            // Guard against zero CO or RO due to underflow.
            let mut g = ro / SCLFAC;
            let mut f: f64 = 1.0;
            let s = co + ro;
            while !(co >= g || f.max(co).max(ca) >= sfmax2 || ro.min(g).min(ra) <= sfmin2) {
                f *= SCLFAC;
                co *= SCLFAC;
                ca *= SCLFAC;
                g /= SCLFAC;
                ro /= SCLFAC;
                ra /= SCLFAC;
            }
            g = co / SCLFAC;
            while !(g < ro || ro.max(ra) >= sfmax2 || f.min(co).min(g).min(ca) <= sfmin2) {
                f /= SCLFAC;
                co /= SCLFAC;
                ca /= SCLFAC;
                g /= SCLFAC;
                ro *= SCLFAC;
                ra *= SCLFAC;
            }

            // Now balance.
            if co + ro >= FACTOR * s {
                continue;
            }
            if f < 1.0 && scale[i] < 1.0 && f * scale[i] <= sfmin1 {
                continue;
            }
            if f > 1.0 && scale[i] > 1.0 && scale[i] >= sfmax1 / f {
                continue;
            }
            let g = 1.0 / f;
            scale[i] *= f;
            noconv = true;
            for j in 0..n {
                a[(i, j)] *= g;
            }
            with_mat_col(a.as_mut(), i, |col| scal(f, col));
            for j in 0..m {
                b[(i, j)] *= g;
            }
            with_mat_col(c.as_mut(), i, |col| scal(f, col));
        }
        if !noconv {
            break;
        }
    }

    let new = snorm_of(a.as_ref(), b.as_ref(), c.as_ref());
    Ok((scale, snorm / new))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn illegal_maxred() {
        let mut a = Mat::<f64>::identity(2, 2);
        let mut b = Mat::<f64>::zeros(2, 1);
        let mut c = Mat::<f64>::zeros(1, 2);
        let r = tb01id(BalanceJob::All, 0.5, a.as_mut(), b.as_mut(), c.as_mut());
        assert_eq!(r, Err(Error::IllegalArgument("MAXRED")));
    }

    #[test]
    fn zero_matrix_keeps_maxred() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut b = Mat::<f64>::zeros(2, 0);
        let mut c = Mat::<f64>::zeros(0, 2);
        let (s, r) = tb01id(BalanceJob::None, 0.0, a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        assert_eq!((s, r), (vec![1.0, 1.0], 0.0));
    }

    #[test]
    fn similarity_preserved() {
        let a0 = mat![[1.0, 1e4], [1e-4, 2.0]];
        let mut a = a0.clone();
        let mut b = Mat::<f64>::zeros(2, 0);
        let mut c = Mat::<f64>::zeros(0, 2);
        let (s, r) = tb01id(BalanceJob::None, 0.0, a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        assert!(r > 1.0);
        for i in 0..2 {
            for j in 0..2 {
                let want = a0[(i, j)] * s[j] / s[i];
                assert!((a[(i, j)] - want).abs() < 1e-12 * want.abs().max(1.0));
            }
        }
        assert!(a[(0, 1)].abs() < 1e3);
    }
}
