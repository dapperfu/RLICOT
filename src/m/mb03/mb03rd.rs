//! MB03RD: block-diagonal reduction of a real Schur matrix by
//! well-conditioned similarity transformations (SSS-MB03RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlapy2::dlapy2;
use crate::la::dnrm2::dnrm2;
use crate::m::mb03::{mb03qx, mb03rx, mb03ry};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, Par};

/// SORT: how the diagonal blocks are formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sort {
    /// 'N': no reordering; a failed block is extended with the eigenvalue
    /// nearest to the mean of its eigenvalues.
    None,
    /// 'S': cluster eigenvalues within TOL, then extend as for `None`.
    Sort,
    /// 'C': no clustering; extend with the eigenvalue closest to the cluster.
    Closest,
    /// 'B': cluster eigenvalues within TOL, then extend as for `Closest`.
    Both,
}

/// Result of [`mb03rd`].
#[derive(Debug, Clone)]
pub struct Mb03rd {
    /// Orders of the diagonal blocks (NBLCKS = `blsize.len()`).
    pub blsize: Vec<usize>,
    /// Real parts of the eigenvalues of A.
    pub wr: Vec<f64>,
    /// Imaginary parts of the eigenvalues of A.
    pub wi: Vec<f64>,
}

/// Purpose: reduce the real Schur matrix `A` to block-diagonal form
/// `X^-1 A X` with nonsingular X whose elementary Sylvester solutions are
/// bounded by `pmax` (>= 1).
/// Rationale: faithful port of the SLICOT loop (MB03RX reorders, MB03RY
/// solves `-A11 P + P A22 = A12`), since block sizes and X depend on its order.
/// Reference: Req: SSS-MB03RD, plans/20261218_173616_complete-slicot-port.md
///
/// `x` is `Some` for JOBX = 'U' (X on entry is updated, e.g. the Schur
/// vectors) and `None` for JOBX = 'N'. `tol` is only used for `Sort::Sort`
/// and `Sort::Both` (<= 0 means relative, 0 the default `eps^(1/4)`).
pub fn mb03rd(sort: Sort, pmax: f64, tol: f64, mut a: MatMut<'_, f64>, mut x: Option<MatMut<'_, f64>>) -> Result<Mb03rd> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if !(pmax >= 1.0) {
        return Err(Error::IllegalArgument("PMAX"));
    }
    if let Some(x) = x.as_ref() {
        if x.nrows() != n || x.ncols() != n {
            return Err(Error::IllegalArgument("X"));
        }
    }
    let mut blsize = Vec::new();
    if n == 0 {
        return Ok(Mb03rd { blsize, wr: vec![], wi: vec![] });
    }
    let safemn = dlamch(Mach::SafeMin) / dlamch(Mach::Precision);
    /* Purpose: SC as in MB03RD.f: 1/SAFEMIN at first, then left by each column normalization
     * (1/norm, or the norm when it is below SAFEMN) and reused as the initial distance D of the
     * next SORT = C/B block search (MB03RD.f lines 328, 518, 582-585).
     * Rationale: The closest-block choice, and so the merged blocks, must match the Fortran.
     * Reference: plans/20261219_211924_check-known-mismatches.md */
    let mut sc = 1.0 / dlamch(Mach::SafeMin);
    let lsort = matches!(sort, Sort::Sort | Sort::Both);
    let near_mean = matches!(sort, Sort::None | Sort::Sort);
    let (mut wr, mut wi) = mb03qx(a.as_ref())?;
    let step = |wi: &[f64], l: usize| if wi[l] == 0.0 { l + 1 } else { l + 2 };
    let mut thresh = 0.0;
    if lsort {
        thresh = tol.abs();
        if thresh == 0.0 {
            thresh = dlamch(Mach::Eps).sqrt().sqrt();
        }
        if tol <= 0.0 {
            let mut emax = 0.0f64;
            let mut l = 0;
            while l < n {
                emax = emax.max(wr[l].hypot(wi[l]));
                l = step(&wi, l);
            }
            thresh *= emax;
        }
    }

    let mut l11 = 0;
    while l11 < n {
        let mut da11 = if wi[l11] == 0.0 { 1 } else { 2 };
        if lsort {
            let mut l22 = l11 + da11;
            let mut k = l22;
            while k < n {
                if (wr[l11] - wr[k]).hypot(wi[l11] - wi[k]) <= thresh {
                    k = mb03rx(l22, k, a.as_mut(), x.as_mut().map(|m| m.as_mut()), &mut wr, &mut wi)?;
                    da11 += if wi[l22] == 0.0 { 1 } else { 2 };
                    l22 = l11 + da11;
                }
                k = step(&wi, k);
            }
        }
        let mut l22 = l11 + da11;
        let mut da22 = 0;
        while l22 < n {
            da22 = n - l22;
            // Save A12' in A21, then solve -A11*P + P*A22 = A12.
            for i in 0..da11 {
                for j in 0..da22 {
                    a[(l22 + j, l11 + i)] = a[(l11 + i, l22 + j)];
                }
            }
            let a11 = a.as_ref().submatrix(l11, l11, da11, da11).to_owned();
            let a22 = a.as_ref().submatrix(l22, l22, da22, da22).to_owned();
            match mb03ry(pmax, a11.as_ref(), a22.as_ref(), a.as_mut().submatrix_mut(l11, l22, da11, da22)) {
                Ok(()) => break,
                Err(Error::Computation { .. }) => {}
                Err(e) => return Err(e),
            }
            for i in 0..da11 {
                for j in 0..da22 {
                    a[(l11 + i, l22 + j)] = a[(l22 + j, l11 + i)];
                    a[(l22 + j, l11 + i)] = 0.0;
                }
            }
            let mut k = l22;
            if near_mean {
                let (mut rav, mut cav) = (0.0, 0.0);
                for i in l11..l22 {
                    rav += wr[i];
                    cav += wi[i].abs();
                }
                rav /= da11 as f64;
                cav /= da11 as f64;
                let mut d = dlapy2(rav - wr[l22], cav - wi[l22]);
                let mut l = step(&wi, l22);
                while l < n {
                    let c = dlapy2(rav - wr[l], cav - wi[l]);
                    if c < d {
                        d = c;
                        k = l;
                    }
                    l = step(&wi, l);
                }
            } else {
                let mut d = sc;
                let mut l = l22;
                while l < n {
                    let mut i = l11;
                    while i < l22 {
                        let c = dlapy2(wr[i] - wr[l], wi[i] - wi[l]);
                        if c < d {
                            d = c;
                            k = l;
                        }
                        i = step(&wi, i);
                    }
                    l = step(&wi, l);
                }
            }
            mb03rx(l22, k, a.as_mut(), x.as_mut().map(|m| m.as_mut()), &mut wr, &mut wi)?;
            da11 += if wi[l22] == 0.0 { 1 } else { 2 };
            l22 = l11 + da11;
        }
        if let Some(x) = x.as_mut() {
            if l22 < n {
                let x11: Mat<f64> = x.as_ref().submatrix(0, l11, n, da11).to_owned();
                let a12 = a.as_ref().submatrix(l11, l22, da11, da22);
                matmul(x.as_mut().submatrix_mut(0, l22, n, da22), Accum::Add, x11.as_ref(), a12, 1.0, Par::Seq);
            }
            for j in l11..l22 {
                sc = dnrm2(x.as_ref().col(j));
                if sc > safemn {
                    for c in l11..l11 + da11 {
                        a[(j, c)] *= sc;
                    }
                    sc = 1.0 / sc;
                    for i in 0..n {
                        x[(i, j)] *= sc;
                    }
                    for i in l11..l11 + da11 {
                        a[(i, j)] *= sc;
                    }
                }
            }
        }
        if l22 < n {
            for i in 0..da11 {
                for j in 0..da22 {
                    a[(l11 + i, l22 + j)] = 0.0;
                    a[(l22 + j, l11 + i)] = 0.0;
                }
            }
        }
        blsize.push(da11);
        l11 = l22;
    }
    Ok(Mb03rd { blsize, wr, wi })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonalizes_triangular() {
        let a0 = mat![[1.0, 2.0, 3.0], [0.0, 2.0, 1.0], [0.0, 0.0, 3.0]];
        let mut a = a0.clone();
        let mut x = Mat::<f64>::identity(3, 3);
        let r = mb03rd(Sort::None, 1e3, 0.0, a.as_mut(), Some(x.as_mut())).unwrap();
        assert_eq!(r.blsize, vec![1, 1, 1]);
        let res = &a0 * &x - &x * &a;
        assert!(res.norm_max() < 1e-13);
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    assert_eq!(a[(i, j)], 0.0);
                }
            }
        }
    }

    #[test]
    fn argument_checks() {
        let mut a = Mat::<f64>::identity(2, 2);
        assert!(mb03rd(Sort::None, 0.5, 0.0, a.as_mut(), None).is_err());
        let mut x = Mat::<f64>::identity(3, 3);
        assert!(mb03rd(Sort::None, 2.0, 0.0, a.as_mut(), Some(x.as_mut())).is_err());
    }
}
