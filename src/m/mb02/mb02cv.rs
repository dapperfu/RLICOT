//! MB02CV: apply the MB02CU transformations to further generator columns / rows (SSS-MB02CV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::mb02cx::hyp_rot;
use super::mb02cy::Struct;
use crate::error::{Error, Result};
use crate::la::dlarf::dlarf;
use crate::la::drot::drot;
use crate::types::Side;
use faer::{Col, MatMut, MatRef, RowRef};

/// Type of generator (Fortran TYPEG), as used in MB02CU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeG {
    /// 'D': column oriented and rank deficient.
    Deficient,
    /// 'C': column oriented, not rank deficient.
    Col,
    /// 'R': row oriented, not rank deficient.
    Row,
}

/// Reflector vector from a stored row: zeros before `d`, implicit 1 at `d`.
fn refl(row: RowRef<'_, f64>, d: usize, len: usize) -> Col<f64> {
    Col::from_fn(len, |t| if t < d { 0.0 } else if t == d { 1.0 } else { row[t] })
}

/// MB02CV: apply the Householder, Givens and modified hyperbolic
/// transformations computed by MB02CU to the generator parts `f1`, `f2`, `g`.
///
/// `TypeG::Deficient` / `TypeG::Col`: `f1` is N-by-K, `f2` is N-by-(P-K),
/// `g` is N-by-Q, `a1` is K-by-K (only referenced for `Deficient`), `a2` is
/// K-by-(P-K), `b` is K-by-Q. `TypeG::Row`: all arrays transposed
/// (`a1` not referenced). `nb` is the block size used in MB02CU (ignored for
/// `Deficient`), `rnk` the rank returned by MB02CU (only used for
/// `Deficient`, `rnk <= K`, and then `Q >= K`). `cs` holds `3K` / `5K`
/// (`Deficient`, P = K / P > K) or `4K` / `6K` (otherwise) entries.
/// With `Struct::Triangular` (not used for `Deficient`), `N >= K`.
/// Purpose: Continue the MB02CU generator reduction on further rows / columns.
/// Rationale: Blocked DLARFT/DLARFB products equal the sequential reflectors,
/// so they are applied one by one in the same order.
/// Reference: Req: SSS-MB02CV, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02cv(
    typeg: TypeG,
    strct: Struct,
    nb: usize,
    rnk: usize,
    a1: MatRef<'_, f64>,
    a2: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    f1: MatMut<'_, f64>,
    f2: MatMut<'_, f64>,
    g: MatMut<'_, f64>,
    cs: &[f64],
) -> Result<()> {
    if typeg == TypeG::Row {
        return mb02cv(
            TypeG::Col,
            strct,
            nb,
            rnk,
            a1,
            a2.transpose(),
            b.transpose(),
            f1.transpose_mut(),
            f2.transpose_mut(),
            g.transpose_mut(),
            cs,
        );
    }
    let (n, k) = (f1.nrows(), f1.ncols());
    let col2 = f2.ncols();
    let q = g.ncols();
    let lrdef = typeg == TypeG::Deficient;
    if f2.nrows() != n {
        return Err(Error::IllegalArgument("F2"));
    }
    if g.nrows() != n {
        return Err(Error::IllegalArgument("G"));
    }
    if lrdef && q < k {
        return Err(Error::IllegalArgument("Q"));
    }
    if lrdef && rnk > k {
        return Err(Error::IllegalArgument("RNK"));
    }
    if lrdef && (a1.nrows() != k || a1.ncols() != k) {
        return Err(Error::IllegalArgument("A1"));
    }
    if col2 > 0 && (a2.nrows() != k || a2.ncols() != col2) {
        return Err(Error::IllegalArgument("A2"));
    }
    if q > 0 && (b.nrows() != k || b.ncols() != q) {
        return Err(Error::IllegalArgument("B"));
    }
    let lcs = match (lrdef, col2 == 0) {
        (true, true) => 3 * k,
        (true, false) => 5 * k,
        (false, true) => 4 * k,
        (false, false) => 6 * k,
    };
    if cs.len() < lcs {
        return Err(Error::IllegalArgument("CS"));
    }
    let ltri = strct == Struct::Triangular;
    if !lrdef && ltri && n < k {
        return Err(Error::IllegalArgument("N"));
    }
    if k.min(n) == 0 || (!lrdef && q == 0 && col2 == 0) {
        return Ok(());
    }
    if lrdef {
        deficient(k, rnk, a1, a2, b, f1, f2, g, cs);
    } else {
        column(ltri, k, nb, a2, b, f1, f2, g, cs);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn deficient(
    k: usize,
    rnk: usize,
    a1: MatRef<'_, f64>,
    a2: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut f1: MatMut<'_, f64>,
    mut f2: MatMut<'_, f64>,
    mut g: MatMut<'_, f64>,
    cs: &[f64],
) {
    let (n, col2, q) = (f1.nrows(), f2.ncols(), g.ncols());
    let pst2 = if col2 == 0 { 2 * k } else { 4 * k };
    let (mut len, mut pos) = (q, 0);
    for i in 0..k {
        if col2 > 1 {
            dlarf(Side::Right, refl(a2.row(i), 0, col2).as_ref(), a2[(i, 0)], f2.as_mut());
        }
        if k > i + 1 {
            let v = refl(a1.row(i).subcols(i, k - i), 0, k - i);
            dlarf(Side::Right, v.as_ref(), cs[pst2 + i], f1.as_mut().subcols_mut(i, k - i));
        }
        if col2 > 0 {
            drot(f1.as_mut().col_mut(i), f2.as_mut().col_mut(0), cs[2 * k + 2 * i], cs[2 * k + 2 * i + 1]);
        }
        if i < rnk {
            if q > 1 {
                dlarf(Side::Right, refl(b.row(i), 0, q).as_ref(), b[(i, 0)], g.as_mut());
            }
            hyp_rot(cs[2 * i], cs[2 * i + 1], f1.as_mut().col_mut(i), g.as_mut().col_mut(0));
        } else {
            // Reductions working on the singular rows.
            if len > 1 {
                let v = refl(b.row(i).subcols(pos, len), 0, len);
                dlarf(Side::Right, v.as_ref(), cs[2 * i], g.as_mut().submatrix_mut(0, pos, n, len));
            }
            len = len.saturating_sub(1);
            pos += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn column(
    ltri: bool,
    k: usize,
    nb: usize,
    a2: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut f1: MatMut<'_, f64>,
    mut f2: MatMut<'_, f64>,
    mut g: MatMut<'_, f64>,
    cs: &[f64],
) {
    let (n, col2, q) = (f1.nrows(), f2.ncols(), g.ncols());
    let len0 = if ltri { n - k } else { n };
    let mut pst2 = 2 * k;
    if col2 > 0 {
        let mut len = len0;
        let nbl = col2.min(nb);
        let mut i = 0;
        // One Givens step on column j of F1 and the first column of F2.
        let givens = |j: usize, len: &mut usize, f1: &mut MatMut<'_, f64>, f2: &mut MatMut<'_, f64>| {
            let (c, s) = (cs[2 * k + 2 * j], cs[2 * k + 2 * j + 1]);
            drot(f1.as_mut().col_mut(j).subrows_mut(0, *len), f2.as_mut().col_mut(0).subrows_mut(0, *len), c, s);
            if ltri {
                *len += 1;
                let r = *len - 1;
                let temp = f1[(r, j)];
                f1[(r, j)] = c * temp;
                f2[(r, 0)] = -s * temp;
                for jj in 1..col2 {
                    f2[(r, jj)] = 0.0;
                }
            }
        };
        if nbl > 0 {
            while i + nbl <= k {
                for j in i..i + nbl {
                    let v = refl(a2.row(j), j - i, col2);
                    dlarf(Side::Right, v.as_ref(), cs[4 * k + j], f2.as_mut().subrows_mut(0, len));
                }
                for j in i..i + nbl {
                    let m = col2.min(j - i + 1);
                    let v = refl(a2.row(j).subcols(0, m), 0, m);
                    dlarf(Side::Right, v.as_ref(), a2[(j, 0)], f2.as_mut().submatrix_mut(0, 0, len, m));
                    givens(j, &mut len, &mut f1, &mut f2);
                }
                i += nbl;
            }
        }
        for j in i..k {
            if col2 > 1 {
                let v = refl(a2.row(j), 0, col2);
                dlarf(Side::Right, v.as_ref(), a2[(j, 0)], f2.as_mut().subrows_mut(0, len));
            }
            givens(j, &mut len, &mut f1, &mut f2);
        }
        pst2 = 5 * k;
    }
    let mut len = len0;
    let nbl = q.min(nb);
    let mut i = 0;
    // One modified hyperbolic step on column j of F1 and the first column of G.
    let hyper = |j: usize, len: &mut usize, f1: &mut MatMut<'_, f64>, g: &mut MatMut<'_, f64>| {
        let (c, s) = (cs[2 * j], cs[2 * j + 1]);
        hyp_rot(c, s, f1.as_mut().col_mut(j).subrows_mut(0, *len), g.as_mut().col_mut(0).subrows_mut(0, *len));
        if ltri {
            *len += 1;
            let r = *len - 1;
            g[(r, 0)] = -s / c * f1[(r, j)];
            f1[(r, j)] /= c;
            for jj in 1..q {
                g[(r, jj)] = 0.0;
            }
        }
    };
    if nbl > 0 {
        while i + nbl <= k {
            for j in i..i + nbl {
                let v = refl(b.row(j), j - i, q);
                dlarf(Side::Right, v.as_ref(), cs[pst2 + j], g.as_mut().subrows_mut(0, len));
            }
            for j in i..i + nbl {
                let m = j - i + 1;
                let v = refl(b.row(j).subcols(0, m), 0, m);
                dlarf(Side::Right, v.as_ref(), b[(j, 0)], g.as_mut().submatrix_mut(0, 0, len, m));
                hyper(j, &mut len, &mut f1, &mut g);
            }
            i += nbl;
        }
    }
    for j in i..k {
        if q > 1 {
            let v = refl(b.row(j), 0, q);
            dlarf(Side::Right, v.as_ref(), b[(j, 0)], g.as_mut().subrows_mut(0, len));
        }
        if q > 0 {
            hyper(j, &mut len, &mut f1, &mut g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    fn val(i: usize, j: usize, seed: usize) -> f64 {
        (((i * 7 + j * 13 + seed * 31) % 17) as f64 - 8.0) / 20.0
    }

    /// Row `r` of a reflector array: entries after offset `d` arbitrary,
    /// returns the orthogonal tau for v = (0.., 1 at d, row[d+1..]).
    fn tau_of(row: &[f64], d: usize) -> f64 {
        2.0 / (1.0 + row[d + 1..].iter().map(|x| x * x).sum::<f64>())
    }

    /// Reflector data whose blocked (offset j - i) and small (leading
    /// j - i + 1 entries, tau in column 0) reflectors are all orthogonal.
    fn reflectors(k: usize, w: usize, nb: usize, seed: usize) -> (Mat<f64>, Vec<f64>) {
        let mut a = Mat::from_fn(k, w, |i, j| val(i, j, seed));
        let mut taus = vec![0.0; k];
        let nbl = w.min(nb);
        for j in 0..k {
            let row: Vec<f64> = (0..w).map(|c| a[(j, c)]).collect();
            if nbl > 0 && j < k - k % nbl {
                let d = j % nbl;
                taus[j] = tau_of(&row, d);
                // small reflector v = (1, row[1..=d]) with tau in column 0
                a[(j, 0)] = if d == 0 { 2.0 } else { 2.0 / (1.0 + row[1..=d].iter().map(|x| x * x).sum::<f64>()) };
            } else {
                a[(j, 0)] = tau_of(&row, 0);
            }
        }
        (a, taus)
    }

    fn rot(t: f64) -> (f64, f64) {
        (t.cos(), t.sin())
    }

    fn check_col(nb: usize, ltri: bool, structured: bool) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let (n, k, col2, q) = (6, 3, 2, 3);
        let (a2, ta) = reflectors(k, col2, nb, 1);
        let (b, tb) = reflectors(k, q, nb, 2);
        let mut cs = vec![0.0; 6 * k];
        for j in 0..k {
            let (c, s) = rot(0.3 + j as f64 * 0.2);
            cs[2 * j] = c;
            cs[2 * j + 1] = s * 0.5;
            cs[2 * j] = (1.0 - cs[2 * j + 1] * cs[2 * j + 1]).sqrt();
            let (c, s) = rot(0.7 + j as f64 * 0.1);
            cs[2 * k + 2 * j] = c;
            cs[2 * k + 2 * j + 1] = s;
            cs[4 * k + j] = ta[j];
            cs[5 * k + j] = tb[j];
        }
        let mut f1 = Mat::from_fn(n, k, |i, j| val(i, j, 3) + if i == j { 3.0 } else { 0.0 });
        let mut f2 = Mat::from_fn(n, col2, |i, j| val(i, j, 4));
        let mut g = Mat::from_fn(n, q, |i, j| val(i, j, 5) * 0.3);
        if structured {
            for r in n - k..n {
                for j in 0..k {
                    if r != n - k + j {
                        f1[(r, j)] = 0.0;
                    }
                }
                for j in 0..col2 {
                    f2[(r, j)] = 0.0;
                }
                for j in 0..q {
                    g[(r, j)] = 0.0;
                }
            }
        }
        let disp = |f1: &Mat<f64>, f2: &Mat<f64>, g: &Mat<f64>| f1 * f1.transpose() + f2 * f2.transpose() - g * g.transpose();
        let before = disp(&f1, &f2, &g);
        let st = if ltri { Struct::Triangular } else { Struct::None };
        let e = Mat::<f64>::zeros(0, 0);
        mb02cv(TypeG::Col, st, nb, 0, e.as_ref(), a2.as_ref(), b.as_ref(), f1.as_mut(), f2.as_mut(), g.as_mut(), &cs)
            .unwrap();
        assert!((disp(&f1, &f2, &g) - before).norm_max() < 1e-12);
        // Row form on the transposed arrays gives the transposed result.
        (f1, f2, g)
    }

    #[test]
    fn column_keeps_displacement() {
        for nb in [0, 1, 2, 5] {
            check_col(nb, false, false);
        }
    }

    #[test]
    fn triangular_matches_full() {
        let (f1, f2, g) = check_col(0, true, true);
        let (h1, h2, h) = check_col(0, false, true);
        assert!((f1 - h1).norm_max() < 1e-13 && (f2 - h2).norm_max() < 1e-13 && (g - h).norm_max() < 1e-13);
    }

    #[test]
    fn row_is_transpose_of_col() {
        let (k, q) = (2, 2);
        let (b, _) = reflectors(k, q, 0, 2);
        let cs = [0.8, 0.6, 0.6, 0.8, 0.0, 0.0, 0.0, 0.0];
        let f1 = Mat::from_fn(3, k, |i, j| val(i, j, 1));
        let g = Mat::from_fn(3, q, |i, j| val(i, j, 2));
        let e = Mat::<f64>::zeros(0, 0);
        let (mut c1, mut c2, mut cg) = (f1.clone(), Mat::<f64>::zeros(3, 0), g.clone());
        mb02cv(TypeG::Col, Struct::None, 0, 0, e.as_ref(), e.as_ref(), b.as_ref(), c1.as_mut(), c2.as_mut(), cg.as_mut(), &cs)
            .unwrap();
        let (mut r1, mut r2, mut rg) = (f1.transpose().to_owned(), Mat::<f64>::zeros(0, 3), g.transpose().to_owned());
        let bt = b.transpose().to_owned();
        mb02cv(TypeG::Row, Struct::None, 0, 0, e.as_ref(), e.as_ref(), bt.as_ref(), r1.as_mut(), r2.as_mut(), rg.as_mut(), &cs)
            .unwrap();
        assert_eq!(c1.transpose().to_owned(), r1);
        assert_eq!(cg.transpose().to_owned(), rg);
    }

    #[test]
    fn deficient_keeps_displacement() {
        let (n, k, col2, q, rnk) = (4, 3, 2, 3, 2);
        let (a2, _) = reflectors(k, col2, 0, 1);
        let (b, _) = reflectors(k, q, 0, 2);
        let mut a1 = Mat::from_fn(k, k, |i, j| val(i, j, 6));
        let mut cs = vec![0.0; 5 * k];
        for i in 0..k {
            let row: Vec<f64> = (i..k).map(|j| a1[(i, j)]).collect();
            cs[4 * k + i] = if row.len() > 1 { tau_of(&row, 0) } else { 0.0 };
            a1[(i, i)] = 9.0; // overwritten by the implicit 1
            let (c, s) = rot(0.4 + i as f64);
            cs[2 * k + 2 * i] = c;
            cs[2 * k + 2 * i + 1] = s;
            if i < rnk {
                cs[2 * i] = 0.8;
                cs[2 * i + 1] = 0.6;
            }
        }
        // singular row rnk: reflector on B[rnk, 0..q] (pos = 0), tau in cs[2*rnk]
        let row: Vec<f64> = (0..q).map(|j| b[(rnk, j)]).collect();
        cs[2 * rnk] = tau_of(&row, 0);
        let mut f1 = Mat::from_fn(n, k, |i, j| val(i, j, 3) + 2.0);
        let mut f2 = Mat::from_fn(n, col2, |i, j| val(i, j, 4));
        let mut g = Mat::from_fn(n, q, |i, j| val(i, j, 5));
        let disp = |f1: &Mat<f64>, f2: &Mat<f64>, g: &Mat<f64>| f1 * f1.transpose() + f2 * f2.transpose() - g * g.transpose();
        let before = disp(&f1, &f2, &g);
        mb02cv(TypeG::Deficient, Struct::None, 0, rnk, a1.as_ref(), a2.as_ref(), b.as_ref(), f1.as_mut(), f2.as_mut(), g.as_mut(), &cs)
            .unwrap();
        assert!((disp(&f1, &f2, &g) - before).norm_max() < 1e-12);
    }

    #[test]
    fn errors() {
        let e = Mat::<f64>::zeros(0, 0);
        let mut f1 = Mat::<f64>::zeros(2, 2);
        let mut f2 = Mat::<f64>::zeros(2, 0);
        let mut g = Mat::<f64>::zeros(2, 1);
        let b = Mat::<f64>::zeros(2, 1);
        let a1 = Mat::<f64>::zeros(2, 2);
        assert_eq!(
            mb02cv(TypeG::Deficient, Struct::None, 0, 0, a1.as_ref(), e.as_ref(), b.as_ref(), f1.as_mut(), f2.as_mut(), g.as_mut(), &[0.0; 6]),
            Err(Error::IllegalArgument("Q"))
        );
        assert_eq!(
            mb02cv(TypeG::Col, Struct::None, 0, 0, e.as_ref(), e.as_ref(), b.as_ref(), f1.as_mut(), f2.as_mut(), g.as_mut(), &[0.0; 3]),
            Err(Error::IllegalArgument("CS"))
        );
    }
}
