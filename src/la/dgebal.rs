//! DGEBAL with JOB = 'S' (LAPACK 3.0 form): diagonal scaling that balances row and column norms.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::idamax::idamax;
use crate::error::{Error, Result};
use faer::MatMut;

/// DGEBAL (JOB = 'S', so ILO = 1, IHI = N): `a := D^-1 a D`; returns diag(D).
/// Follows reference LAPACK 3.0 (off-diagonal 1-norms, scaling by powers of 8),
/// the version that produced the SLICOT example results; LAPACK 3.5+ uses
/// 2-norms and powers of 2, so balanced matrices differ by powers of 2.
/// Fails with IllegalArgument("A") when a NaN is met.
pub fn dgebal_scale(mut a: MatMut<'_, f64>) -> Result<Vec<f64>> {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    let mut scale = vec![1.0; n];
    const SCLFAC: f64 = 8.0;
    const FACTOR: f64 = 0.95;
    let sfmin1 = SAFE_MIN / PRECISION;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1.0 / sfmin2;
    let mut noconv = true;
    while noconv {
        noconv = false;
        for i in 0..n {
            let mut c: f64 = (0..n).filter(|&j| j != i).map(|j| a[(j, i)].abs()).sum();
            let mut r: f64 = (0..n).filter(|&j| j != i).map(|j| a[(i, j)].abs()).sum();
            let ica = idamax(a.as_ref().col(i));
            let mut ca = a[(ica, i)].abs();
            let ira = idamax(a.as_ref().row(i).transpose());
            let mut ra = a[(i, ira)].abs();
            if c == 0.0 || r == 0.0 {
                continue;
            }
            if (c + ca + r + ra).is_nan() {
                return Err(Error::IllegalArgument("A"));
            }
            let mut g = r / SCLFAC;
            let mut f = 1.0f64;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f *= SCLFAC;
                c *= SCLFAC;
                ca *= SCLFAC;
                r /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = c / SCLFAC;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
                f /= SCLFAC;
                c /= SCLFAC;
                g /= SCLFAC;
                ca /= SCLFAC;
                r *= SCLFAC;
                ra *= SCLFAC;
            }
            if c + r >= FACTOR * s {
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
            for j in 0..n {
                a[(j, i)] *= f;
            }
        }
    }
    Ok(scale)
}

/// DGEBAL job (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalanceJob {
    /// 'N': nothing is done.
    None,
    /// 'P': permute only.
    Permute,
    /// 'S': scale only.
    Scale,
    /// 'B': permute, then scale rows/columns `ilo..ihi`.
    Both,
}

/// Result of [`dgebal`].
#[derive(Debug, Clone, PartialEq)]
pub struct Balance {
    /// First row/column of the balanced block (0-based, Fortran ILO - 1).
    pub ilo: usize,
    /// One past the last row/column of the balanced block (Fortran IHI).
    pub ihi: usize,
    /// Fortran SCALE: for `j` outside `ilo..ihi` the 1-based index of the row
    /// and column interchanged with `j`; inside it the scaling factor.
    pub scale: Vec<f64>,
}

/// DGEBAL (reference LAPACK 3.0, the version behind the SLICOT example
/// results): permute `a` to isolate eigenvalues and/or balance rows and
/// columns `ilo..ihi` by powers of 8, so `a := D^-1 P^T a P D`.
/// Fails with IllegalArgument("A") when a NaN is met or `a` is not square.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgebal(job: BalanceJob, mut a: MatMut<'_, f64>) -> Result<Balance> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    let mut scale = vec![1.0; n];
    if n == 0 || job == BalanceJob::None {
        return Ok(Balance { ilo: 0, ihi: n, scale });
    }
    // 1-based k..=l is the active block.
    let mut k = 1usize;
    let mut l = n;
    let swap = |a: &mut MatMut<'_, f64>, j: usize, m: usize, k: usize, l: usize| {
        if j != m {
            for r in 0..l {
                let t = a[(r, j - 1)];
                a[(r, j - 1)] = a[(r, m - 1)];
                a[(r, m - 1)] = t;
            }
            for c in k - 1..n {
                let t = a[(j - 1, c)];
                a[(j - 1, c)] = a[(m - 1, c)];
                a[(m - 1, c)] = t;
            }
        }
    };
    if job != BalanceJob::Scale {
        'rows: loop {
            for j in (1..=l).rev() {
                if (1..=l).all(|i| i == j || a[(j - 1, i - 1)] == 0.0) {
                    scale[l - 1] = j as f64;
                    swap(&mut a, j, l, k, l);
                    if l == 1 {
                        return Ok(Balance { ilo: 0, ihi: 1, scale });
                    }
                    l -= 1;
                    continue 'rows;
                }
            }
            break;
        }
        'cols: loop {
            for j in k..=l {
                if (k..=l).all(|i| i == j || a[(i - 1, j - 1)] == 0.0) {
                    scale[k - 1] = j as f64;
                    swap(&mut a, j, k, k, l);
                    k += 1;
                    continue 'cols;
                }
            }
            break;
        }
    }
    for s in scale.iter_mut().take(l).skip(k - 1) {
        *s = 1.0;
    }
    if job == BalanceJob::Permute {
        return Ok(Balance { ilo: k - 1, ihi: l, scale });
    }
    const SCLFAC: f64 = 8.0;
    const FACTOR: f64 = 0.95;
    let sfmin1 = SAFE_MIN / PRECISION;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1.0 / sfmin2;
    let mut noconv = true;
    while noconv {
        noconv = false;
        for i in k - 1..l {
            let mut c: f64 = (k - 1..l).filter(|&j| j != i).map(|j| a[(j, i)].abs()).sum();
            let mut r: f64 = (k - 1..l).filter(|&j| j != i).map(|j| a[(i, j)].abs()).sum();
            let ica = idamax(a.as_ref().col(i).subrows(0, l));
            let mut ca = a[(ica, i)].abs();
            let ira = idamax(a.as_ref().row(i).subcols(k - 1, n - k + 1).transpose());
            let mut ra = a[(i, ira + k - 1)].abs();
            if c == 0.0 || r == 0.0 {
                continue;
            }
            if (c + ca + r + ra).is_nan() {
                return Err(Error::IllegalArgument("A"));
            }
            let mut g = r / SCLFAC;
            let mut f = 1.0f64;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f *= SCLFAC;
                c *= SCLFAC;
                ca *= SCLFAC;
                r /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = c / SCLFAC;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
                f /= SCLFAC;
                c /= SCLFAC;
                g /= SCLFAC;
                ca /= SCLFAC;
                r *= SCLFAC;
                ra *= SCLFAC;
            }
            if c + r >= FACTOR * s {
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
            for j in k - 1..n {
                a[(i, j)] *= g;
            }
            for j in 0..l {
                a[(j, i)] *= f;
            }
        }
    }
    Ok(Balance { ilo: k - 1, ihi: l, scale })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn balances() {
        let a0 = mat![[1.0, 1000.0], [0.001, 1.0]];
        let mut a = a0.clone();
        let d = dgebal_scale(a.as_mut()).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(a[(i, j)], a0[(i, j)] * d[j] / d[i]);
            }
        }
        assert!(a[(0, 1)].abs() < 100.0);
    }

    #[test]
    fn both_isolates_and_balances() {
        // Row 3 has zero off-diagonals: eigenvalue 7 is isolated at the bottom.
        let a0 = mat![[1.0, 1000.0, 2.0], [0.001, 1.0, 3.0], [0.0, 0.0, 7.0]];
        let mut a = a0.clone();
        let b = dgebal(BalanceJob::Both, a.as_mut()).unwrap();
        assert_eq!((b.ilo, b.ihi), (0, 2));
        assert_eq!(b.scale[2], 3.0);
        assert_eq!(a[(2, 2)], 7.0);
        assert!(a[(0, 1)].abs() < 100.0);
        let mut p = a0.clone();
        let bp = dgebal(BalanceJob::Permute, p.as_mut()).unwrap();
        assert_eq!((bp.ilo, bp.ihi), (0, 2));
        assert_eq!(p, a0);
    }
}
