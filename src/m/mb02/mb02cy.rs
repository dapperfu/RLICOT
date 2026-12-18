//! MB02CY: apply the MB02CX transformations to further generator columns / rows (SSS-MB02CY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::mb02cx::{hyp_rot, TypeT};
use crate::error::{Error, Result};
use crate::la::dlarf::dlarf;
use crate::la::dormqr::dormqr;
use crate::types::{Side, Trans};
use faer::{Col, MatMut, MatRef};

/// Structure of the generators (Fortran STRUCT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Struct {
    /// 'T': the trailing block of the positive generator is lower / upper
    /// triangular and the trailing block of the negative generator is zero.
    Triangular,
    /// 'N': no special structure.
    None,
}

/// MB02CY: apply the transformations computed by [`mb02cx`](super::mb02cx)
/// (`h` = its output `b`, `cs` = its returned vector) to more of the generator.
///
/// `TypeT::Row`: `a` is P-by-N, `b` is Q-by-N, `h` is Q-by-K.
/// `TypeT::Col`: `a` is N-by-P, `b` is N-by-Q, `h` is K-by-Q. `P >= K`, and
/// `N >= K` with `Struct::Triangular`. `cs.len() >= 2K + min(K, Q)`.
/// With `Struct::Triangular` the QR factor is not applied (as in the Fortran).
/// Purpose: Continue the generator reduction on the remaining columns / rows.
/// Reference: Req: SSS-MB02CY, plans/20261218_173616_complete-slicot-port.md
pub fn mb02cy(
    typet: TypeT,
    strct: Struct,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    h: MatRef<'_, f64>,
    cs: &[f64],
) -> Result<()> {
    if typet == TypeT::Col {
        return mb02cy(TypeT::Row, strct, a.transpose_mut(), b.transpose_mut(), h.transpose(), cs);
    }
    let (p, n) = (a.nrows(), a.ncols());
    let (q, k) = (h.nrows(), h.ncols());
    if k > p {
        return Err(Error::IllegalArgument("K"));
    }
    if b.nrows() != q || b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if cs.len() < 2 * k + k.min(q) {
        return Err(Error::IllegalArgument("CS"));
    }
    if strct == Struct::Triangular && n < k {
        return Err(Error::IllegalArgument("N"));
    }
    if n.min(k).min(q) == 0 {
        return Ok(());
    }
    let tri = strct == Struct::Triangular;
    if !tri {
        dormqr(Side::Left, Trans::Yes, h.subcols(0, k.min(q)), &cs[2 * k..2 * k + k.min(q)], b.as_mut());
    }
    for i in 0..k {
        let m = (i + 1).min(q);
        let ci = if tri { n - k + i } else { n };
        let v = Col::from_fn(m, |t| if t == 0 { 1.0 } else { h[(t, i)] });
        dlarf(Side::Left, v.as_ref(), h[(0, i)], b.as_mut().submatrix_mut(0, 0, m, ci));
        let (c, s) = (cs[2 * i], cs[2 * i + 1]);
        hyp_rot(
            c,
            s,
            a.as_mut().row_mut(i).subcols_mut(0, ci).transpose_mut(),
            b.as_mut().row_mut(0).subcols_mut(0, ci).transpose_mut(),
        );
        if tri {
            let j = n - k + i;
            b[(0, j)] = -s / c * a[(i, j)];
            a[(i, j)] /= c;
            for r in 1..q {
                b[(r, j)] = 0.0;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::mb02cx::mb02cx;
    use super::*;
    use faer::{mat, Mat};

    fn displacement(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
        a.transpose() * a - b.transpose() * b
    }

    /// The transformations are J-orthogonal, so A^T A - B^T B is kept.
    #[test]
    fn row_keeps_displacement() {
        let a0 = mat![[4.0, 1.0, 0.5, 0.3], [0.0, 3.0, 0.2, -0.1], [0.0, 0.0, 0.7, 0.4]];
        let b0 = mat![[0.5, 0.3, 0.1, 0.2], [0.2, -0.4, 0.3, 0.6]];
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let cs = mb02cx(TypeT::Row, a.as_mut().subcols_mut(0, 2), b.as_mut().subcols_mut(0, 2)).unwrap();
        let h = b.subcols(0, 2).to_owned();
        let (mut a2, mut b2) = (a.subcols(2, 2).to_owned(), b.subcols(2, 2).to_owned());
        mb02cy(TypeT::Row, Struct::None, a2.as_mut(), b2.as_mut(), h.as_ref(), &cs).unwrap();
        let mut af = a.clone();
        af.as_mut().subcols_mut(2, 2).copy_from(&a2);
        let mut bf = Mat::<f64>::zeros(2, 4);
        bf.as_mut().subcols_mut(2, 2).copy_from(&b2);
        let mut a1 = Mat::<f64>::zeros(3, 4);
        a1.as_mut().subcols_mut(0, 4).copy_from(&af);
        for i in 0..3 {
            for j in 0..i.min(2) {
                a1[(i, j)] = 0.0;
            }
        }
        // rows of A beyond K = 2 were not touched by the first block reduction
        for j in 0..2 {
            a1[(2, j)] = a0[(2, j)];
        }
        assert!((displacement(&a1, &bf) - displacement(&a0, &b0)).norm_max() < 1e-12);
    }

    #[test]
    fn col_is_transpose_of_row() {
        let a0 = mat![[4.0, 1.0], [0.0, 3.0]];
        let b0 = mat![[0.5, 0.3], [0.2, -0.4]];
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let cs = mb02cx(TypeT::Row, a.as_mut(), b.as_mut()).unwrap();
        let x = mat![[0.3, 0.1, 0.2], [0.5, -0.2, 0.1]];
        let y = mat![[0.1, 0.2, 0.0], [0.3, 0.1, 0.2]];
        for st in [Struct::None, Struct::Triangular] {
            let (mut xr, mut yr) = (x.clone(), y.clone());
            mb02cy(TypeT::Row, st, xr.as_mut(), yr.as_mut(), b.as_ref(), &cs).unwrap();
            let (mut xc, mut yc) = (x.transpose().to_owned(), y.transpose().to_owned());
            let bt = b.transpose().to_owned();
            mb02cy(TypeT::Col, st, xc.as_mut(), yc.as_mut(), bt.as_ref(), &cs).unwrap();
            assert_eq!(xr.transpose().to_owned(), xc);
            assert_eq!(yr.transpose().to_owned(), yc);
        }
    }

    /// With Q = 1 the Householder steps are identities and the triangular
    /// shortcut equals the full update on a structured trailing block.
    #[test]
    fn triangular_matches_full_for_q1() {
        let mut a = mat![[4.0, 1.0], [0.0, 3.0]];
        let mut b = mat![[0.5, 0.3]];
        let cs = mb02cx(TypeT::Row, a.as_mut(), b.as_mut()).unwrap();
        // A(i, N-K+i+1..) = 0, B(:, N-K..) = 0 with N = 3, K = 2
        let x = mat![[0.3, 0.1, 0.0], [0.5, -0.2, 0.1]];
        let y = mat![[0.4, 0.0, 0.0]];
        let (mut x1, mut y1) = (x.clone(), y.clone());
        mb02cy(TypeT::Row, Struct::Triangular, x1.as_mut(), y1.as_mut(), b.as_ref(), &cs).unwrap();
        let (mut x2, mut y2) = (x.clone(), y.clone());
        mb02cy(TypeT::Row, Struct::None, x2.as_mut(), y2.as_mut(), b.as_ref(), &cs).unwrap();
        assert!((x1 - x2).norm_max() < 1e-14 && (y1 - y2).norm_max() < 1e-14);
    }

    #[test]
    fn errors() {
        let h = Mat::<f64>::zeros(1, 2);
        let mut a = Mat::<f64>::zeros(1, 3);
        let mut b = Mat::<f64>::zeros(1, 3);
        assert_eq!(
            mb02cy(TypeT::Row, Struct::None, a.as_mut(), b.as_mut(), h.as_ref(), &[0.0; 5]),
            Err(Error::IllegalArgument("K"))
        );
        let mut a = Mat::<f64>::zeros(2, 3);
        assert_eq!(
            mb02cy(TypeT::Row, Struct::None, a.as_mut(), b.as_mut(), h.as_ref(), &[0.0; 4]),
            Err(Error::IllegalArgument("CS"))
        );
    }
}
