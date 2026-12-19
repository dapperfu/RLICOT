//! DTGSYL (TRANS = 'N', IJOB = 0): generalized Sylvester equation
//! `A*R - L*B = scale*C`, `D*R - L*E = scale*F`.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use faer::{Mat, MatMut, MatRef};

/// Block boundaries `(start, size)` of an upper quasi-triangular matrix.
fn blocks(t: MatRef<'_, f64>) -> Vec<(usize, usize)> {
    let n = t.nrows();
    let mut out = Vec::new();
    let mut k = 0;
    while k < n {
        let s = if k + 1 < n && t[(k + 1, k)] != 0.0 { 2 } else { 1 };
        out.push((k, s));
        k += s;
    }
    out
}

/// Solve the small dense system `z*x = rhs` with complete pivoting
/// (DGETC2 + DGESC2). Returns `false` when a pivot is below the
/// DGETC2 threshold, i.e. the system is (nearly) singular.
fn solve_small(mut z: Mat<f64>, rhs: &mut [f64]) -> bool {
    let n = z.nrows();
    let mut jpiv: Vec<usize> = (0..n).collect();
    let maxabs = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .fold(0.0f64, |m, (i, j)| m.max(z[(i, j)].abs()));
    let smin = (PRECISION * maxabs).max(SAFE_MIN / PRECISION);
    let mut ok = true;
    for k in 0..n {
        let (mut ip, mut jp, mut xmax) = (k, k, -1.0);
        for i in k..n {
            for j in k..n {
                if z[(i, j)].abs() > xmax {
                    (ip, jp, xmax) = (i, j, z[(i, j)].abs());
                }
            }
        }
        if ip != k {
            for j in 0..n {
                let t = z[(k, j)];
                z[(k, j)] = z[(ip, j)];
                z[(ip, j)] = t;
            }
            rhs.swap(k, ip);
        }
        if jp != k {
            for i in 0..n {
                let t = z[(i, k)];
                z[(i, k)] = z[(i, jp)];
                z[(i, jp)] = t;
            }
            jpiv.swap(k, jp);
        }
        if z[(k, k)].abs() < smin {
            ok = false;
            z[(k, k)] = smin;
        }
        for i in k + 1..n {
            let l = z[(i, k)] / z[(k, k)];
            for j in k + 1..n {
                z[(i, j)] -= l * z[(k, j)];
            }
            rhs[i] -= l * rhs[k];
        }
    }
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for j in i + 1..n {
            s -= z[(i, j)] * rhs[j];
        }
        rhs[i] = s / z[(i, i)];
    }
    let y = rhs.to_vec();
    for k in 0..n {
        rhs[jpiv[k]] = y[k];
    }
    ok
}

/// Purpose: DTGSYL with TRANS = 'N', IJOB = 0. `(a, d)` (`m x m`) and
/// `(b, e)` (`n x n`) are in generalized Schur form (`a`, `b` upper
/// quasi-triangular, `d`, `e` upper triangular). On exit `c` holds R and
/// `f` holds L. Returns `scale` (always 1 here).
/// Rationale: block back-substitution of DTGSY2; each block system is solved
/// with complete pivoting as in DGETC2/DGESC2.
/// Constraints: (nearly) common generalized eigenvalues give
/// `Error::Computation { info: 1 }` (LAPACK INFO > 0).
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
    let ab = blocks(a);
    let bb = blocks(b);
    let mut ok = true;
    for &(js, nb) in &bb {
        for &(is, mb) in ab.iter().rev() {
            let k = mb * nb;
            let mut z = Mat::<f64>::zeros(2 * k, 2 * k);
            let mut rhs = vec![0.0; 2 * k];
            // Unknowns: vec(R_ij) (column-major) then vec(L_ij).
            for q in 0..nb {
                for p in 0..mb {
                    let row = p + q * mb;
                    rhs[row] = c[(is + p, js + q)];
                    rhs[k + row] = f[(is + p, js + q)];
                    for pp in 0..mb {
                        z[(row, pp + q * mb)] = a[(is + p, is + pp)];
                        z[(k + row, pp + q * mb)] = d[(is + p, is + pp)];
                    }
                    for qq in 0..nb {
                        z[(row, k + p + qq * mb)] = -b[(js + qq, js + q)];
                        z[(k + row, k + p + qq * mb)] = -e[(js + qq, js + q)];
                    }
                }
            }
            ok &= solve_small(z, &mut rhs);
            for q in 0..nb {
                for p in 0..mb {
                    c[(is + p, js + q)] = rhs[p + q * mb];
                    f[(is + p, js + q)] = rhs[k + p + q * mb];
                }
            }
            // C(1:is-1, J) -= A(1:is-1, I) R; F(1:is-1, J) -= D(1:is-1, I) R.
            for q in 0..nb {
                for i in 0..is {
                    let (mut sa, mut sd) = (0.0, 0.0);
                    for p in 0..mb {
                        let r = c[(is + p, js + q)];
                        sa += a[(i, is + p)] * r;
                        sd += d[(i, is + p)] * r;
                    }
                    c[(i, js + q)] -= sa;
                    f[(i, js + q)] -= sd;
                }
            }
            // C(I, je+1:n) += L B(J, je+1:n); F(I, je+1:n) += L E(J, je+1:n).
            for j in js + nb..n {
                for p in 0..mb {
                    let (mut sb, mut se) = (0.0, 0.0);
                    for q in 0..nb {
                        let l = f[(is + p, js + q)];
                        sb += l * b[(js + q, j)];
                        se += l * e[(js + q, j)];
                    }
                    c[(is + p, j)] += sb;
                    f[(is + p, j)] += se;
                }
            }
        }
    }
    if !ok {
        return Err(Error::Computation { info: 1, reason: "common or close generalized eigenvalues" });
    }
    Ok(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn solves_coupled_equation() {
        let a = mat![[1.0, 2.0, 0.5], [-3.0, 1.0, 0.2], [0.0, 0.0, 4.0]];
        let d = mat![[2.0, 0.3, 0.1], [0.0, 1.5, -0.4], [0.0, 0.0, 1.0]];
        let b = mat![[-1.0, 0.7], [0.0, -2.0]];
        let e = mat![[1.0, 0.2], [0.0, 3.0]];
        let c0 = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let f0 = mat![[-1.0, 0.5], [0.25, 2.0], [1.0, -3.0]];
        let (mut r, mut l) = (c0.clone(), f0.clone());
        let s = dtgsyl(a.as_ref(), b.as_ref(), r.as_mut(), d.as_ref(), e.as_ref(), l.as_mut()).unwrap();
        assert_eq!(s, 1.0);
        let res1 = &a * &r - &l * &b - &c0;
        let res2 = &d * &r - &l * &e - &f0;
        assert!(res1.norm_max() < 1e-12 && res2.norm_max() < 1e-12);
    }

    #[test]
    fn detects_common_eigenvalues() {
        let a = mat![[2.0]];
        let d = mat![[1.0]];
        let mut c = mat![[1.0]];
        let mut f = mat![[1.0]];
        let r = dtgsyl(a.as_ref(), a.as_ref(), c.as_mut(), d.as_ref(), d.as_ref(), f.as_mut());
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
    }
}
