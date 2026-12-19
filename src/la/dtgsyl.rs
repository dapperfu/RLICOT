//! DTGSYL (TRANS = 'N', IJOB = 0): solve the generalized Sylvester equation
//! `A*R - L*B = scale*C`, `D*R - L*E = scale*F`.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use faer::{Mat, MatMut, MatRef};

/// Block boundaries `(start, len)` of an upper quasi-triangular matrix.
fn blocks(t: MatRef<'_, f64>) -> Vec<(usize, usize)> {
    let n = t.nrows();
    let mut out = Vec::new();
    let mut k = 0;
    while k < n {
        let len = if k + 1 < n && t[(k + 1, k)] != 0.0 { 2 } else { 1 };
        out.push((k, len));
        k += len;
    }
    out
}

/// Solve `z*x = rhs` in place by Gaussian elimination with complete pivoting
/// (DGETC2/DGESC2). Returns false when a pivot is below `smin`.
fn solve_small(z: &mut Mat<f64>, rhs: &mut [f64], smin: f64) -> bool {
    let n = rhs.len();
    let mut colp: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let (mut pi, mut pj, mut mx) = (k, k, -1.0);
        for j in k..n {
            for i in k..n {
                if z[(i, j)].abs() > mx {
                    (pi, pj, mx) = (i, j, z[(i, j)].abs());
                }
            }
        }
        if mx < smin {
            return false;
        }
        for j in 0..n {
            let t = z[(k, j)];
            z[(k, j)] = z[(pi, j)];
            z[(pi, j)] = t;
        }
        rhs.swap(k, pi);
        for i in 0..n {
            let t = z[(i, k)];
            z[(i, k)] = z[(i, pj)];
            z[(i, pj)] = t;
        }
        colp.swap(k, pj);
        for i in k + 1..n {
            let f = z[(i, k)] / z[(k, k)];
            for j in k..n {
                z[(i, j)] -= f * z[(k, j)];
            }
            rhs[i] -= f * rhs[k];
        }
    }
    let mut y = vec![0.0; n];
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|j| z[(k, j)] * y[j]).sum();
        y[k] = (rhs[k] - s) / z[(k, k)];
    }
    for k in 0..n {
        rhs[colp[k]] = y[k];
    }
    true
}

/// Purpose: DTGSYL with TRANS = 'N', IJOB = 0. `(a, d)` are `m x m` and
/// `(b, e)` are `n x n`, in generalized Schur form (`a`, `b` upper
/// quasi-triangular, `d`, `e` upper triangular). On exit `c` holds R and
/// `f` holds L (both `m x n`). Returns `scale` (always 1 here).
/// Rationale: The block back-substitution of DTGSY2 is followed; each
/// diagonal block system (order up to 8) is solved by complete-pivoting
/// elimination. A singular block system gives `Error::Computation { info: 1 }`
/// (common or close eigenvalues).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtgsyl(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    e: MatRef<'_, f64>,
    mut f: MatMut<'_, f64>,
) -> Result<f64> {
    let (m, n) = (a.nrows(), b.nrows());
    if a.ncols() != m || d.nrows() != m || d.ncols() != m {
        return Err(Error::IllegalArgument("A/D"));
    }
    if b.ncols() != n || e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("B/E"));
    }
    if c.nrows() != m || c.ncols() != n || f.nrows() != m || f.ncols() != n {
        return Err(Error::IllegalArgument("C/F"));
    }
    if m == 0 || n == 0 {
        return Ok(1.0);
    }
    let eps = dlamch(Mach::Precision);
    let smlnum = dlamch(Mach::SafeMin) / eps;
    let ablk = blocks(a);
    for &(js, nb) in &blocks(b) {
        for &(is, mb) in ablk.iter().rev() {
            let k = mb * nb;
            // Unknowns: vec(R_ij) (k entries) then vec(L_ij) (k entries), column-major.
            let mut z = Mat::<f64>::zeros(2 * k, 2 * k);
            let mut rhs = vec![0.0; 2 * k];
            for q in 0..nb {
                for p in 0..mb {
                    let row = p + q * mb;
                    rhs[row] = c[(is + p, js + q)];
                    rhs[k + row] = f[(is + p, js + q)];
                    // (A_ii R)(p,q) and (D_ii R)(p,q)
                    for t in 0..mb {
                        z[(row, t + q * mb)] += a[(is + p, is + t)];
                        z[(k + row, t + q * mb)] += d[(is + p, is + t)];
                    }
                    // -(L B_jj)(p,q) and -(L E_jj)(p,q)
                    for t in 0..nb {
                        z[(row, k + p + t * mb)] -= b[(js + t, js + q)];
                        z[(k + row, k + p + t * mb)] -= e[(js + t, js + q)];
                    }
                }
            }
            let mut zmax: f64 = 0.0;
            for j in 0..2 * k {
                for i in 0..2 * k {
                    zmax = zmax.max(z[(i, j)].abs());
                }
            }
            if !solve_small(&mut z, &mut rhs, smlnum.max(eps * zmax)) {
                return Err(Error::Computation { info: 1, reason: "common or close eigenvalues" });
            }
            for q in 0..nb {
                for p in 0..mb {
                    c[(is + p, js + q)] = rhs[p + q * mb];
                    f[(is + p, js + q)] = rhs[k + p + q * mb];
                }
            }
            // C(:is, blk) -= A(:is, iblk) R ; F(:is, blk) -= D(:is, iblk) R
            for q in 0..nb {
                for i in 0..is {
                    let (mut sa, mut sd) = (0.0, 0.0);
                    for t in 0..mb {
                        let r = c[(is + t, js + q)];
                        sa += a[(i, is + t)] * r;
                        sd += d[(i, is + t)] * r;
                    }
                    c[(i, js + q)] -= sa;
                    f[(i, js + q)] -= sd;
                }
            }
            // C(iblk, je+1:) += L B(jblk, je+1:) ; F(iblk, je+1:) += L E(jblk, je+1:)
            for j in js + nb..n {
                for p in 0..mb {
                    let (mut sb, mut se) = (0.0, 0.0);
                    for t in 0..nb {
                        let l = f[(is + p, js + t)];
                        sb += l * b[(js + t, j)];
                        se += l * e[(js + t, j)];
                    }
                    c[(is + p, j)] += sb;
                    f[(is + p, j)] += se;
                }
            }
        }
    }
    Ok(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn solves_quasi_triangular_pair() {
        let a = mat![[1.0, 2.0, 0.5], [-3.0, 1.0, 0.2], [0.0, 0.0, 4.0]];
        let d = mat![[2.0, 0.1, 0.3], [0.0, 1.5, 0.4], [0.0, 0.0, 1.0]];
        let b = mat![[-1.0, 0.7], [0.0, -2.0]];
        let e = mat![[1.0, 0.2], [0.0, 3.0]];
        let c0 = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let f0 = mat![[0.5, -1.0], [2.0, 0.0], [1.0, 1.0]];
        let (mut r, mut l) = (c0.clone(), f0.clone());
        let s = dtgsyl(a.as_ref(), b.as_ref(), r.as_mut(), d.as_ref(), e.as_ref(), l.as_mut()).unwrap();
        assert_eq!(s, 1.0);
        let r1 = &a * &r - &l * &b - &c0;
        let r2 = &d * &r - &l * &e - &f0;
        assert!(r1.norm_max() < 1e-12 && r2.norm_max() < 1e-12);
    }

    #[test]
    fn common_eigenvalue_is_reported() {
        let a = mat![[1.0]];
        let d = mat![[1.0]];
        let mut c = mat![[1.0]];
        let mut f = mat![[1.0]];
        assert!(dtgsyl(a.as_ref(), a.as_ref(), c.as_mut(), d.as_ref(), d.as_ref(), f.as_mut()).is_err());
    }
}
