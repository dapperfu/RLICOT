//! TC04AD: state-space realization of a polynomial matrix fraction (SSS-TC04AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab07::ab07md;
use crate::error::{Error, Result};
use crate::la::dgecon::dgecon;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetri::dgetri;
use crate::la::dgetrs::dgetrs;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::t::tc01::{tc01od, Leri};
use crate::types::Trans;
use faer::Mat;

/// Realization `(A, B, C, D)` returned by [`tc04ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tc04ad {
    /// Order N = sum of INDEX.
    pub n: usize,
    /// Reciprocal 1-norm condition estimate of the leading coefficient of P(s).
    pub rcond: f64,
    /// N-by-N state matrix (observable companion form for `Leri::Left`).
    pub a: Mat<f64>,
    /// N-by-M input matrix.
    pub b: Mat<f64>,
    /// P-by-N output matrix.
    pub c: Mat<f64>,
    /// P-by-M feedthrough matrix.
    pub d: Mat<f64>,
}

/// TC04AD: state-space `(A,B,C,D)` with `C*inv(sI-A)*B + D = inv(P(s))*Q(s)`
/// (`Leri::Left`) or `Q(s)*inv(P(s))` (`Leri::Right`).
///
/// `index` holds the row (Left, length p) or column (Right, length m) degrees
/// of P(s). `pcoeff[k]` (porm-by-porm) and `qcoeff[k]` (p-by-m) are the
/// coefficient matrices as in the Fortran PCOEFF(.,.,k+1), QCOEFF(.,.,k+1);
/// at least kpcoef = max(index)+1 of them must be given and only those are
/// referenced. The inputs are not modified.
/// Errors: `Computation { info: 1 }` when the leading coefficient matrix of
/// P(s) is singular to working precision (rcond <= eps).
/// Reference: Req: SSS-TC04AD, plans/20261218_173616_complete-slicot-port.md
pub fn tc04ad(
    leri: Leri,
    m: usize,
    p: usize,
    index: &[usize],
    pcoeff: &[Mat<f64>],
    qcoeff: &[Mat<f64>],
) -> Result<Tc04ad> {
    let left = leri == Leri::Left;
    let (pwork, mwork) = if left { (p, m) } else { (m, p) };
    if index.len() < pwork {
        return Err(Error::IllegalArgument("INDEX"));
    }
    let index = &index[..pwork];
    let n: usize = index.iter().sum();
    let kpcoef = index.iter().copied().max().unwrap_or(0) + 1;
    if m == 0 || p == 0 {
        return Ok(Tc04ad {
            n: 0,
            rcond: 1.0,
            a: Mat::zeros(0, 0),
            b: Mat::zeros(0, m),
            c: Mat::zeros(p, 0),
            d: Mat::zeros(p, m),
        });
    }
    if pcoeff.len() < kpcoef || pcoeff[..kpcoef].iter().any(|x| x.nrows() != pwork || x.ncols() != pwork) {
        return Err(Error::IllegalArgument("PCOEFF"));
    }
    if qcoeff.len() < kpcoef || qcoeff[..kpcoef].iter().any(|x| x.nrows() != p || x.ncols() != m) {
        return Err(Error::IllegalArgument("QCOEFF"));
    }
    let mut pc: Vec<Mat<f64>> = pcoeff[..kpcoef].to_vec();
    let mut qc: Vec<Mat<f64>> = qcoeff[..kpcoef].to_vec();
    if !left {
        // Work on the dual left fraction; qc becomes m-by-p.
        tc01od(Leri::Right, &mut pc, &mut qc)?;
    }

    let mut lu = pc[0].clone();
    let anorm = dlange(Norm::One, lu.as_ref());
    let (ipiv, _) = dgetrf(lu.as_mut());
    let rcond = dgecon(Norm::One, lu.as_ref(), anorm);
    if rcond <= dlamch(Mach::Eps) {
        return Err(Error::Computation { info: 1, reason: "leading coefficient matrix of P(s) is singular" });
    }

    let mut a = Mat::<f64>::zeros(n, n);
    for i in 1..n {
        a[(i, i - 1)] = 1.0;
    }
    let mut b = Mat::<f64>::zeros(n, mwork);
    let mut c = Mat::<f64>::zeros(pwork, n);
    let mut w = Mat::<f64>::zeros(pwork, 1);
    // 1-based IBIAS/IA as in the Fortran.
    let mut ibias = 2usize;
    for i in 0..pwork {
        if index[i] == 0 {
            continue;
        }
        ibias += index[i];
        for k in 2..=index[i] + 1 {
            let ia = ibias - k - 1;
            for j in 0..pwork {
                w[(j, 0)] = -pc[k - 1][(i, j)];
            }
            dgetrs(Trans::Yes, lu.as_ref(), &ipiv, w.as_mut());
            let mut ja = 0usize;
            for j in 0..pwork {
                if index[j] != 0 {
                    ja += index[j];
                    a[(ia, ja - 1)] = w[(j, 0)];
                }
            }
            for j in 0..mwork {
                b[(ia, j)] = qc[k - 1][(i, j)];
            }
            for j in 0..pwork {
                c[(j, ia)] = pc[k - 1][(i, j)];
            }
        }
    }
    let mut d = qc[0].clone();
    dgetrs(Trans::No, lu.as_ref(), &ipiv, d.as_mut());
    // B -= C' * D with plain in-order sums.
    for j in 0..mwork {
        for r in 0..n {
            let mut s = 0.0;
            for l in 0..pwork {
                s += c[(l, r)] * d[(l, j)];
            }
            b[(r, j)] -= s;
        }
    }
    let mut inv = lu;
    dgetri(inv.as_mut(), &ipiv);
    let mut c = Mat::<f64>::zeros(pwork, n);
    let mut jc = 0usize;
    for j in 0..pwork {
        if index[j] != 0 {
            jc += index[j];
            for r in 0..pwork {
                c[(r, jc - 1)] = inv[(r, j)];
            }
        }
    }
    if !left {
        let dual = ab07md(a.as_mut(), b.as_ref(), c.as_ref(), Some(d.as_ref()))?;
        b = dual.b;
        c = dual.c;
        d = dual.d.unwrap();
    }
    Ok(Tc04ad { n, rcond, a, b, c, d })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn example() -> (Vec<Mat<f64>>, Vec<Mat<f64>>) {
        let pc = vec![
            mat![[2.0, 4.0], [5.0, 3.0]],
            mat![[3.0, -1.0], [7.0, 2.0]],
            mat![[1.0, -1.0], [-6.0, 2.0]],
        ];
        let qc = vec![
            mat![[6.0, 1.0], [1.0, 4.0]],
            mat![[-1.0, 7.0], [1.0, 1.0]],
            mat![[5.0, 5.0], [1.0, -1.0]],
        ];
        (pc, qc)
    }

    #[test]
    fn left_example() {
        let (pc, qc) = example();
        let r = tc04ad(Leri::Left, 2, 2, &[2, 2], &pc, &qc).unwrap();
        assert_eq!(r.n, 4);
        assert!((r.rcond - 0.25).abs() < 5e-3);
        assert!((r.a[(0, 1)] - 0.5714).abs() < 1e-4);
        assert!((r.b[(3, 1)] + 5.0714).abs() < 1e-4);
        assert!((r.d[(0, 1)] - 0.9286).abs() < 1e-4);
    }

    #[test]
    fn right_matches_transpose_of_left_dual() {
        // Right fraction of the transposed data realizes the transposed T(s).
        let (pc, qc) = example();
        let pt: Vec<_> = pc.iter().map(|x| x.transpose().to_owned()).collect();
        let qt: Vec<_> = qc.iter().map(|x| x.transpose().to_owned()).collect();
        let l = tc04ad(Leri::Left, 2, 2, &[2, 2], &pc, &qc).unwrap();
        let r = tc04ad(Leri::Right, 2, 2, &[2, 2], &pt, &qt).unwrap();
        assert_eq!(r.a, l.a.transpose().to_owned());
        assert_eq!(r.d, l.d.transpose().to_owned());
    }

    #[test]
    fn errors_and_quick_return() {
        let (pc, qc) = example();
        let z = vec![Mat::<f64>::zeros(2, 2); 3];
        assert!(matches!(tc04ad(Leri::Left, 2, 2, &[2, 2], &z, &qc), Err(Error::Computation { info: 1, .. })));
        assert!(tc04ad(Leri::Left, 2, 2, &[2], &pc, &qc).is_err());
        assert_eq!(tc04ad(Leri::Left, 0, 2, &[2, 2], &pc, &qc).unwrap().n, 0);
    }
}
