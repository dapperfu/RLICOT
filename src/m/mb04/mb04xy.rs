//! MB04XY: apply the bidiagonalization reflectors to selected columns (SSS-MB04XY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarf::dlarf;
use crate::types::Side;
use faer::{Col, MatMut, MatRef};

/// Which columns of `U` or `V` are transformed (Fortran 'A', 'S', 'N').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobUv {
    /// Not referenced.
    None,
    /// All `m` (for `U`) or `n` (for `V`) columns.
    All,
    /// The first `min(m, n)` columns.
    Some,
}

/// Purpose: overwrite column `i` of `U` by `Q U(:,i)` and of `V` by
/// `P V(:,i)` for every `i` with `inul[i]`, where `X = Q B P^T` was
/// bidiagonalized by DGEBRD (`x`, `taup`, `tauq` as returned by it;
/// SLICOT's `TAUP` belongs to `Q`).
/// Rationale: reflectors applied one by one in reverse order, as in the Fortran.
/// Assumptions: `u` has `m` rows and `v` has `n` rows, each with at least as
/// many columns as the job requires; `inul` covers those columns. `X` is not modified.
/// Reference: Req: SSS-MB04XY, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb04xy(
    jobu: JobUv,
    jobv: JobUv,
    x: MatRef<'_, f64>,
    taup: &[f64],
    tauq: &[f64],
    mut u: MatMut<'_, f64>,
    mut v: MatMut<'_, f64>,
    inul: &[bool],
) -> Result<()> {
    let (m, n) = x.shape();
    let p = m.min(n);
    let ncol = |job: JobUv, all: usize| match job {
        JobUv::All => all,
        JobUv::Some => p,
        JobUv::None => 0,
    };
    let (ncu, ncv) = (ncol(jobu, m), ncol(jobv, n));
    if ncu > 0 && (u.nrows() != m || u.ncols() < ncu) {
        return Err(Error::IllegalArgument("U"));
    }
    if ncv > 0 && (v.nrows() != n || v.ncols() < ncv) {
        return Err(Error::IllegalArgument("V"));
    }
    if inul.len() < ncu.max(ncv) {
        return Err(Error::IllegalArgument("INUL"));
    }
    if p == 0 {
        return Ok(());
    }
    let ioff = usize::from(m < n);
    let im = (m - 1).min(n);
    if taup.len() < im {
        return Err(Error::IllegalArgument("TAUP"));
    }
    for i in (0..ncu).filter(|&i| inul[i]) {
        for l in (0..im).rev() {
            if taup[l] != 0.0 {
                let r = l + ioff;
                let w = Col::from_fn(m - r, |k| if k == 0 { 1.0 } else { x[(r + k, l)] });
                dlarf(Side::Left, w.as_ref(), taup[l], u.as_mut().submatrix_mut(r, i, m - r, 1));
            }
        }
    }
    let im = (n - 1).min(m);
    if tauq.len() < im {
        return Err(Error::IllegalArgument("TAUQ"));
    }
    for i in (0..ncv).filter(|&i| inul[i]) {
        for l in (0..im).rev() {
            if tauq[l] != 0.0 {
                let c = l + 1 - ioff;
                let w = Col::from_fn(n - c, |k| if k == 0 { 1.0 } else { x[(l, c + k)] });
                dlarf(Side::Left, w.as_ref(), tauq[l], v.as_mut().submatrix_mut(c, i, n - c, 1));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn applies_reflectors() {
        // 2x2, m >= n: one left reflector in column 0 (v = [1, 1], tau = 1),
        // no right reflector (n - 1 = 1 but tauq = 0).
        let x = mat![[9.0, 9.0], [1.0, 9.0]];
        let mut u = Mat::<f64>::identity(2, 2);
        let mut v = Mat::<f64>::identity(2, 2);
        mb04xy(JobUv::All, JobUv::All, x.as_ref(), &[1.0, 0.0], &[0.0], u.as_mut(), v.as_mut(), &[true, false])
            .unwrap();
        assert_eq!(u, mat![[0.0, 0.0], [-1.0, 1.0]]);
        assert_eq!(v, Mat::<f64>::identity(2, 2));
    }
}
