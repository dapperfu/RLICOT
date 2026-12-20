//! SB02OY: extended (and compressed) matrix pencil of a Riccati problem (SSS-SB02OY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgeqlf::dgeqlf;
use crate::la::dormql::dormql;
use crate::la::simd::{dot, mat_col};
use crate::la::dtrcon::{dtrcon, Norm};
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatRef};

/// Problem type (Fortran TYPE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProblemType {
    /// 'O': optimal control.
    Optimal,
    /// 'S': spectral factorization.
    Spectral,
}

/// Whether `B` and `R` or `G = B R^-1 B'` are given (Fortran JOBB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jobb {
    /// 'B': `B` (n-by-m) and `R` are given; the pencil is compressed to order 2n.
    B,
    /// 'G': the `uplo` triangle of `G` (n-by-n) is given in `b`; `L = 0`.
    G,
}

/// Which of `Q`, `R` are given in factored form (Fortran FACT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fact {
    /// 'N': `Q` and `R` given.
    None,
    /// 'C': `C` given, `Q = C'C`.
    C,
    /// 'D': `D` given, `R = D'D` (optimal) or `R = D + D'` (spectral).
    D,
    /// 'B': both `C` and `D` given.
    Both,
}

/// Result of SB02OY.
#[derive(Debug, Clone)]
pub struct Sb02oy {
    /// The 2n-by-2n matrix `A_f` of the pencil `lambda B_f - A_f`.
    pub af: Mat<f64>,
    /// The 2n-by-2n matrix `B_f`; `None` for continuous time with `Jobb::G`
    /// and `E = I` (not constructed).
    pub bf: Option<Mat<f64>>,
    /// For `Jobb::B`, the reciprocal condition number of the m-by-m lower
    /// triangular factor obtained by the compression.
    pub rcond: Option<f64>,
}

/// SB02OY: build the extended pencil (1) or (2) of the SLICOT documentation
/// for optimal control or spectral factorization, and for `Jobb::B` compress
/// it from order 2n+m to 2n by a QL factorization.
///
/// * `a` (n-by-n), `b`: `B` (n-by-m) or `G` (`uplo` triangle), see [`Jobb`].
/// * `q`: `uplo` triangle of `Q` (n-by-n) for `Fact::None`/`Fact::D`, else
///   `C` (p-by-n). For `ProblemType::Spectral` with `Jobb::B`, the leading m
///   rows of `q` are also used as `C` (p = m).
/// * `r`: required for `Jobb::B`: `uplo` triangle of `R` (m-by-m) for
///   `Fact::None`/`Fact::C`, else `D` (p-by-m). Not referenced for `Jobb::G`.
/// * `l`: cross weighting `L` (n-by-m), `None` for `L = 0`; not referenced for `Jobb::G`.
/// * `e`: descriptor matrix `E` (n-by-n), `None` for `E = I`.
/// * `tol`: lower bound on the reciprocal condition number of the factor;
///   `tol <= 0` uses machine epsilon. Not referenced for `Jobb::G`.
///
/// Errors: `Computation { info: 1 }` if the extended pencil is singular.
#[allow(clippy::too_many_arguments)]
pub fn sb02oy(
    typ: ProblemType,
    dico: Dico,
    jobb: Jobb,
    fact: Fact,
    uplo: Uplo,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    r: Option<MatRef<'_, f64>>,
    l: Option<MatRef<'_, f64>>,
    e: Option<MatRef<'_, f64>>,
    tol: f64,
) -> Result<Sb02oy> {
    let n = a.nrows();
    let optc = typ == ProblemType::Optimal;
    let discr = dico == Dico::Discrete;
    let ljobb = jobb == Jobb::B;
    let lfacq = matches!(fact, Fact::C | Fact::Both);
    let lfacr = matches!(fact, Fact::D | Fact::Both);
    let luplo = uplo == Uplo::Upper;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || (!ljobb && b.ncols() != n) {
        return Err(Error::IllegalArgument("B"));
    }
    let m = if ljobb { b.ncols() } else { 0 };
    let r = if ljobb { Some(r.ok_or(Error::IllegalArgument("R"))?) } else { None };
    let l = if ljobb { l } else { None };
    // P: rows of C and/or D.
    let p = if ljobb && !optc {
        m
    } else if lfacq {
        q.nrows()
    } else if lfacr && ljobb {
        r.unwrap().nrows()
    } else {
        0
    };
    if q.ncols() != n || (!lfacq && q.nrows() != n) || q.nrows() < p {
        return Err(Error::IllegalArgument("Q"));
    }
    if let Some(r) = r {
        let ok = if lfacr { r.nrows() == p && r.ncols() == m } else { r.nrows() == m && r.ncols() == m };
        if !ok || (!optc && lfacr && p != m) {
            return Err(Error::IllegalArgument("R"));
        }
    }
    if let Some(l) = l {
        if l.nrows() != n || l.ncols() != m {
            return Err(Error::IllegalArgument("L"));
        }
    }
    if let Some(e) = e {
        if e.nrows() != n || e.ncols() != n {
            return Err(Error::IllegalArgument("E"));
        }
    }
    let ljobe = e.is_none();
    let n2 = 2 * n;
    let nnm = n2 + m;
    if n == 0 {
        let bf = (ljobb || discr || !ljobe).then(|| Mat::zeros(0, 0));
        return Ok(Sb02oy { af: Mat::zeros(0, 0), bf, rcond: None });
    }
    // Reference: plans/20261219_184953_simd-vectorization.md
    let sym = |s: MatRef<'_, f64>, i: usize, j: usize| if (i <= j) == luplo { s[(i, j)] } else { s[(j, i)] };

    let mut af = Mat::<f64>::zeros(nnm, nnm);
    // First block column: A, Q (or C'C), L'.
    af.as_mut().submatrix_mut(0, 0, n, n).copy_from(a);
    for j in 0..n {
        for i in 0..n {
            af[(n + i, j)] = if lfacq {
                dot(&mat_col(q, i), &mat_col(q, j))
            } else {
                sym(q, i, j)
            };
        }
    }
    if let Some(l) = l {
        af.as_mut().submatrix_mut(n2, 0, m, n).copy_from(l.transpose());
    }
    // Second block column.
    if !(discr || ljobb) {
        for j in 0..n {
            for i in 0..n {
                af[(i, n + j)] = -sym(b, i, j);
            }
        }
    }
    for j in 0..n {
        if discr {
            for i in 0..n {
                af[(n + i, n + j)] = match e {
                    None => if i == j { -1.0 } else { 0.0 },
                    Some(e) => -e[(j, i)],
                };
            }
        } else {
            for i in 0..n {
                af[(n + i, n + j)] = a[(j, i)];
            }
            if ljobb {
                for i in 0..m {
                    af[(n2 + i, n + j)] = if optc { b[(j, i)] } else { q[(i, j)] };
                }
            }
        }
    }
    // Third block column.
    if let Some(r) = r {
        for j in 0..m {
            for i in 0..n {
                af[(i, n2 + j)] = if optc { b[(i, j)] } else { q[(j, i)] };
            }
            if let Some(l) = l {
                for i in 0..n {
                    af[(n + i, n2 + j)] = l[(i, j)];
                }
            }
            for i in 0..m {
                af[(n2 + i, n2 + j)] = if !lfacr {
                    sym(r, i, j)
                } else if optc {
                    dot(&mat_col(r, i), &mat_col(r, j))
                } else {
                    r[(i, j)] + r[(j, i)]
                };
            }
        }
    }
    if !ljobb && !discr && ljobe {
        return Ok(Sb02oy { af: af.as_ref().submatrix(0, 0, n2, n2).to_owned(), bf: None, rcond: None });
    }

    let mut bf = Mat::<f64>::zeros(nnm, n2);
    match e {
        None => (0..n).for_each(|i| bf[(i, i)] = 1.0),
        Some(e) => bf.as_mut().submatrix_mut(0, 0, n, n).copy_from(e),
    }
    if discr && !ljobb {
        for j in 0..n {
            for i in 0..n {
                bf[(i, n + j)] = sym(b, i, j);
            }
        }
    }
    for j in 0..n {
        if discr {
            for i in 0..n {
                bf[(n + i, n + j)] = -a[(j, i)];
            }
            if ljobb {
                for i in 0..m {
                    bf[(n2 + i, n + j)] = if optc { -b[(j, i)] } else { -q[(i, j)] };
                }
            }
        } else {
            for i in 0..n {
                bf[(n + i, n + j)] = match e {
                    None => if i == j { -1.0 } else { 0.0 },
                    Some(e) => -e[(j, i)],
                };
            }
        }
    }
    if !ljobb {
        return Ok(Sb02oy {
            af: af.as_ref().submatrix(0, 0, n2, n2).to_owned(),
            bf: Some(bf.as_ref().submatrix(0, 0, n2, n2).to_owned()),
            rcond: None,
        });
    }

    // Compress the pencil lambda BF - AF with the QL factorization of AF(:, 2n+1:).
    let (mut left, mut right) = af.as_mut().split_at_col_mut(n2);
    let tau = dgeqlf(right.as_mut());
    dormql(Side::Left, Trans::Yes, right.as_ref(), &tau, left.as_mut());
    dormql(Side::Left, Trans::Yes, right.as_ref(), &tau, bf.as_mut());
    let toldef = if tol <= 0.0 { EPS } else { tol };
    let rcond = dtrcon(Norm::One, Uplo::Lower, Diag::NonUnit, af.as_ref().submatrix(n2, n2, m, m));
    if rcond <= toldef {
        return Err(Error::Computation { info: 1, reason: "the extended matrix pencil is singular" });
    }
    Ok(Sb02oy {
        af: af.as_ref().submatrix(0, 0, n2, n2).to_owned(),
        bf: Some(bf.as_ref().submatrix(0, 0, n2, n2).to_owned()),
        rcond: Some(rcond),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn jobb_g_continuous_and_discrete() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let g = mat![[1.0, 5.0], [99.0, 2.0]];
        let q = mat![[3.0, 99.0], [-1.0, 1.0]];
        let c = sb02oy(ProblemType::Optimal, Dico::Continuous, Jobb::G, Fact::None, Uplo::Upper,
            a.as_ref(), g.as_ref(), q.transpose(), None, None, None, 0.0).unwrap();
        let e = mat![[1.0, 2.0, -1.0, -5.0], [3.0, 4.0, -5.0, -2.0], [3.0, -1.0, 1.0, 3.0], [-1.0, 1.0, 2.0, 4.0]];
        assert_eq!(c.af, e);
        assert!(c.bf.is_none());
        let d = sb02oy(ProblemType::Optimal, Dico::Discrete, Jobb::G, Fact::None, Uplo::Lower,
            a.as_ref(), g.transpose(), q.as_ref(), None, None, None, 0.0).unwrap();
        let ea = mat![[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [3.0, -1.0, -1.0, 0.0], [-1.0, 1.0, 0.0, -1.0]];
        let eb = mat![[1.0, 0.0, 1.0, 5.0], [0.0, 1.0, 5.0, 2.0], [0.0, 0.0, -1.0, -3.0], [0.0, 0.0, -2.0, -4.0]];
        assert_eq!(d.af, ea);
        assert_eq!(d.bf.unwrap(), eb);
    }

    #[test]
    fn jobb_b_compression() {
        // Deflating subspaces are preserved: compare with the uncompressed
        // pencil through the generalized eigenvalues' characteristic
        // polynomial at a few points: det(s BF - AF) of the compressed pencil
        // is proportional to det(s Be - Ae) of the extended one.
        let a = mat![[0.0, 1.0], [-2.0, -3.0]];
        let b = mat![[0.0], [1.0]];
        let q = mat![[1.0, 0.0], [0.0, 1.0]];
        let r = mat![[2.0]];
        let res = sb02oy(ProblemType::Optimal, Dico::Continuous, Jobb::B, Fact::None, Uplo::Upper,
            a.as_ref(), b.as_ref(), q.as_ref(), Some(r.as_ref()), None, None, 0.0).unwrap();
        let rc = res.rcond.unwrap();
        assert!(rc > 0.0 && rc <= 1.0);
        let (af, bf) = (res.af, res.bf.unwrap());
        // Equivalent 2n pencil with G = B R^-1 B'.
        let g = &b * b.transpose() * 0.5;
        let h = sb02oy(ProblemType::Optimal, Dico::Continuous, Jobb::G, Fact::None, Uplo::Upper,
            a.as_ref(), g.as_ref(), q.as_ref(), None, None, Some(Mat::<f64>::identity(2, 2).as_ref()), 0.0).unwrap();
        let (ah, bh) = (h.af, h.bf.unwrap());
        let det = |m: Mat<f64>| m.determinant();
        let ratio = |s: f64| det(&bf * s - &af) / det(&bh * s - &ah);
        let r0 = ratio(0.3);
        for s in [1.7, -2.1, 5.0] {
            assert!((ratio(s) - r0).abs() < 1e-10 * r0.abs());
        }
    }

    #[test]
    fn singular_pencil() {
        let a = mat![[1.0]];
        let q = mat![[1.0]];
        let r = mat![[0.0]];
        let res = sb02oy(ProblemType::Optimal, Dico::Discrete, Jobb::B, Fact::None, Uplo::Upper,
            a.as_ref(), Mat::<f64>::zeros(1, 1).as_ref(), q.as_ref(), Some(r.as_ref()), None, None, 0.0);
        assert!(matches!(res, Err(Error::Computation { info: 1, .. })));
    }
}
