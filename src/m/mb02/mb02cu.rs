//! MB02CU: bring the first blocks of a generator to proper form (SSS-MB02CU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgelq2::dgelq2;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dlartg::dlartg;
use crate::m::ma02::ma02fd;
use crate::types::Side;
use faer::{Col, MatMut, MatRef};

/// Type of the generator (Fortran TYPEG).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Typeg {
    /// `'D'`: column oriented, rank deficiencies expected.
    Deficient,
    /// `'C'`: column oriented, no rank deficiencies expected.
    Column,
    /// `'R'`: row oriented, no rank deficiencies expected.
    Row,
}

/// Results of [`mb02cu`] besides the overwritten arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct Mb02cuOutput {
    /// `Typeg::Deficient`: number of linearly independent columns of the
    /// reduced generator. `None` for the other types (RNK not set).
    pub rnk: Option<usize>,
    /// `Typeg::Deficient`: `ipvt[i] = r` means row `i` of the proper generator
    /// is the reduced row `r` (0-based) of the input. Empty for other types.
    pub ipvt: Vec<usize>,
    /// Rotation parameters and Householder scalar factors for MB02CV;
    /// length 3K / 5K (`Deficient`, P = K / P > K) or 4K / 6K (otherwise).
    pub cs: Vec<f64>,
}

/// MB02CU: bring the first K rows (columns for `Typeg::Row`) of the
/// generator `[a1 a2 | b]` to proper form by Householder, Givens and modified
/// hyperbolic transformations; the information is stored for MB02CV.
///
/// * `a1`: K-by-K leading block of the positive generator. Lower triangular
///   for `Column`, upper triangular for `Row` (the other triangle is not
///   referenced). On exit, the proper generator (lower trapezoidal K-by-RNK
///   part plus Householder information for `Deficient`).
/// * `a2`: K-by-(P-K) (`Deficient`, `Column`) or (P-K)-by-K (`Row`); on exit
///   Householder information.
/// * `b`: negative generator, K-by-Q (`Deficient`, `Column`, Q >= K for
///   `Deficient`) or Q-by-K (`Row`); on exit Householder information.
/// * `nb`: block size for `Column`/`Row`; 0 selects the unblocked algorithm.
/// * `tol`: deficiency tolerance for `Deficient` on the hyperbolic row norms.
///
/// Fails with INFO = 1 when the generator is (numerically) indefinite
/// (`Deficient`) or semidefinite (`Column`, `Row`).
///
/// Purpose: Port of SLICOT MB02CU for the Toeplitz generator reductions.
/// Rationale: The row type runs the column algorithm on transposed views; blocked
/// reflectors are applied one by one, which equals DLARFB.
/// Reference: Req: SSS-MB02CU, plans/20261218_173616_complete-slicot-port.md
pub fn mb02cu(
    typeg: Typeg,
    nb: usize,
    mut a1: MatMut<'_, f64>,
    mut a2: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    tol: f64,
) -> Result<Mb02cuOutput> {
    let k = a1.nrows();
    if a1.ncols() != k {
        return Err(Error::IllegalArgument("A1"));
    }
    let row = typeg == Typeg::Row;
    let (a2k, col2) = if row { (a2.ncols(), a2.nrows()) } else { (a2.nrows(), a2.ncols()) };
    let (bk, q) = if row { (b.ncols(), b.nrows()) } else { (b.nrows(), b.ncols()) };
    if a2k != k && col2 != 0 {
        return Err(Error::IllegalArgument("A2"));
    }
    if bk != k && q != 0 {
        return Err(Error::IllegalArgument("B"));
    }
    let deficient = typeg == Typeg::Deficient;
    if deficient && q < k {
        return Err(Error::IllegalArgument("Q"));
    }
    let cs_len = match (deficient, col2 == 0) {
        (true, true) => 3 * k,
        (true, false) => 5 * k,
        (false, true) => 4 * k,
        (false, false) => 6 * k,
    };
    let mut out = Mb02cuOutput { rnk: None, ipvt: Vec::new(), cs: vec![0.0; cs_len] };
    if deficient {
        out.rnk = Some(0);
    }
    if k == 0 || (!deficient && q == 0 && col2 == 0) {
        return Ok(out);
    }
    match typeg {
        Typeg::Deficient => {
            let (rnk, ipvt) = deficient_alg(k, a1, a2, b, tol, &mut out.cs)?;
            out.rnk = Some(rnk);
            out.ipvt = ipvt;
        }
        Typeg::Column => column_alg(k, nb, a1, a2, b, &mut out.cs)?,
        // The row algorithm is the column algorithm on the transposed arrays.
        Typeg::Row => column_alg(
            k,
            nb,
            a1.as_mut().transpose_mut(),
            a2.as_mut().transpose_mut(),
            b.as_mut().transpose_mut(),
            &mut out.cs,
        )?,
    }
    Ok(out)
}

fn indefinite() -> Error {
    Error::Computation { info: 1, reason: "generator is (numerically) indefinite or semidefinite" }
}

/// Euclidean norm of `m[i, c0..c0+len]` (DNRM2 on a row).
fn nrm2(m: MatRef<'_, f64>, i: usize, c0: usize, len: usize) -> f64 {
    (c0..c0 + len).fold(0.0f64, |s, j| s.hypot(m[(i, j)]))
}

/// DLARFG on `m[j, c0..c0+len]` and DLARF from the right on rows `j+1..` of
/// the same columns. `m[j, c0]` holds beta on exit; returns tau.
fn house(mut m: MatMut<'_, f64>, j: usize, c0: usize, len: usize) -> f64 {
    let (top, bottom) = m.as_mut().split_at_row_mut(j + 1);
    let mut r = top.row_mut(j).subcols_mut(c0, len).transpose_mut();
    let (mut alpha, x) = r.as_mut().split_at_row_mut(1);
    let tau = dlarfg(&mut alpha[0], x);
    if bottom.nrows() > 0 {
        let v = Col::from_fn(len, |t| if t == 0 { 1.0 } else { r[t] });
        dlarf(Side::Right, v.as_ref(), tau, bottom.subcols_mut(c0, len));
    }
    tau
}

/// DGELQ2 on rows `i..i+ib` of `m`, then the block reflector (DLARFT/DLARFB)
/// applied from the right to rows `i+ib..`, reflector by reflector.
fn block_lq(mut m: MatMut<'_, f64>, i: usize, ib: usize, tau: &mut [f64]) {
    let n = m.ncols();
    let (top, mut bottom) = m.as_mut().split_at_row_mut(i + ib);
    let mut blk = top.subrows_mut(i, ib);
    dgelq2(blk.as_mut(), tau);
    for t in 0..ib.min(n) {
        let v = Col::from_fn(n - t, |c| if c == 0 { 1.0 } else { blk[(t, t + c)] });
        dlarf(Side::Right, v.as_ref(), tau[t], bottom.as_mut().subcols_mut(t, n - t));
    }
}

/// Plane rotation (DROT) of `x[j+1.., cx]` and `y[j+1.., 0]`.
fn rot_below(mut x: MatMut<'_, f64>, cx: usize, mut y: MatMut<'_, f64>, j: usize, c: f64, s: f64) {
    for r in j + 1..x.nrows() {
        let (u, w) = (x[(r, cx)], y[(r, 0)]);
        x[(r, cx)] = c * u + s * w;
        y[(r, 0)] = c * w - s * u;
    }
}

/// Modified hyperbolic rotation of `a1[j+1.., j]` and `b[j+1.., 0]`.
fn hyp_below(mut a1: MatMut<'_, f64>, mut b: MatMut<'_, f64>, j: usize, c: f64, s: f64) {
    for r in j + 1..a1.nrows() {
        a1[(r, j)] = a1[(r, j)] / c - s / c * b[(r, 0)];
        b[(r, 0)] = c * b[(r, 0)] - s * a1[(r, j)];
    }
}

/// Swap rows `p` and `i` of a generator part.
fn swap_rows(mut m: MatMut<'_, f64>, p: usize, i: usize) {
    for c in 0..m.ncols() {
        let t = m[(p, c)];
        m[(p, c)] = m[(i, c)];
        m[(i, c)] = t;
    }
}

/// Annihilate row `j` of `a2` and `a1[j, j+1..]` into `a1[j, j]` (shared by
/// both stages of the deficient algorithm).
fn reduce_positive(k: usize, mut a1: MatMut<'_, f64>, mut a2: MatMut<'_, f64>, j: usize, pst2: usize, cs: &mut [f64]) {
    let col2 = a2.ncols();
    let mut alpha2 = 0.0;
    if col2 > 1 {
        let tau2 = house(a2.as_mut(), j, 0, col2);
        alpha2 = a2[(j, 0)];
        a2[(j, 0)] = tau2;
    } else if col2 > 0 {
        alpha2 = a2[(j, 0)];
        a2[(j, 0)] = 0.0;
    }
    if k > j + 1 {
        cs[pst2 + j] = house(a1.as_mut(), j, j, k - j);
    }
    let mut alpha = a1[(j, j)];
    if col2 > 0 {
        let (c, s, r) = dlartg(alpha, alpha2);
        alpha = r;
        rot_below(a1.as_mut(), j, a2.as_mut(), j, c, s);
        cs[2 * k + 2 * j] = c;
        cs[2 * k + 2 * j + 1] = s;
    }
    a1[(j, j)] = alpha;
}

/// Signed hyperbolic norm `sign(a-b) sqrt(|a-b|) sqrt(a+b)` of `a = |x|`, `b = |y|`.
fn hyp_norm(x: f64, y: f64) -> f64 {
    let (a, b) = (x.abs(), y.abs());
    let d = a - b;
    let v = d.abs().sqrt() * (a + b).sqrt();
    if d >= 0.0 {
        v
    } else {
        -v
    }
}

fn deficient_alg(
    k: usize,
    mut a1: MatMut<'_, f64>,
    mut a2: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    tol: f64,
    cs: &mut [f64],
) -> Result<(usize, Vec<usize>)> {
    let col2 = a2.ncols();
    let q = b.ncols();
    let pst2 = if col2 == 0 { 2 * k } else { 4 * k };
    let mut ipvt: Vec<usize> = (0..k).collect();
    let mut dw = vec![0.0; 3 * k];
    for i in 0..k {
        dw[i] = nrm2(a1.as_ref(), i, 0, k).hypot(nrm2(a2.as_ref(), i, 0, col2));
        dw[i + k] = dw[i];
        dw[i + 2 * k] = nrm2(b.as_ref(), i, 0, q);
    }
    let mut rnk = 0;
    for i in 0..k {
        let mut dmax = hyp_norm(dw[i], dw[i + 2 * k]);
        let mut imax = i;
        for j in i + 1..k {
            let t = hyp_norm(dw[j], dw[j + 2 * k]);
            if t > dmax {
                imax = j;
                dmax = t;
            }
        }
        if dmax > tol {
            let pvt = imax;
            if pvt != i {
                swap_rows(a1.as_mut(), pvt, i);
                swap_rows(a2.as_mut(), pvt, i);
                swap_rows(b.as_mut(), pvt, i);
                ipvt.swap(pvt, i);
                dw[pvt] = dw[i];
                dw[k + pvt] = dw[k + i];
                dw[2 * k + pvt] = dw[2 * k + i];
            }
            reduce_positive(k, a1.as_mut(), a2.as_mut(), i, pst2, cs);
            let beta = if q > 1 {
                let tau2 = house(b.as_mut(), i, 0, q);
                let beta = b[(i, 0)];
                b[(i, 0)] = tau2;
                beta
            } else {
                let beta = b[(i, 0)];
                b[(i, 0)] = 0.0;
                beta
            };
            let (c, s) = ma02fd(&mut a1[(i, i)], beta).map_err(|_| indefinite())?;
            hyp_below(a1.as_mut(), b.as_mut(), i, c, s);
            cs[2 * i] = c;
            cs[2 * i + 1] = s;
            // Downdate the norms in A1.
            for j in i + 1..k {
                let temp = 1.0 - (a1[(j, i)].abs() / dw[j]).powi(2);
                let temp2 = 1.0 + 0.05 * temp * (dw[j] / dw[k + j]).powi(2);
                if temp2 == 1.0 {
                    dw[j] = nrm2(a1.as_ref(), j, i + 1, k - i - 1).hypot(nrm2(a2.as_ref(), j, 0, col2));
                    dw[k + j] = dw[j];
                    dw[2 * k + j] = nrm2(b.as_ref(), j, 0, q);
                } else if temp >= 0.0 {
                    dw[j] *= temp.sqrt();
                } else {
                    dw[j] = -dw[j] * (-temp).sqrt();
                }
            }
            rnk += 1;
        } else if dmax.abs() < tol {
            // Positive semidefinite displacement: LQ with row pivoting on
            // the leftover negative part.
            for j in i..k {
                dw[j] = nrm2(b.as_ref(), j, 0, q);
                dw[j + k] = dw[j];
            }
            let mut len = q;
            let mut pos = 0;
            for j in i..k {
                let mut pvt = j;
                for t in j + 1..k {
                    if dw[t].abs() > dw[pvt].abs() {
                        pvt = t;
                    }
                }
                if pvt != j {
                    swap_rows(a1.as_mut(), pvt, j);
                    swap_rows(a2.as_mut(), pvt, j);
                    swap_rows(b.as_mut(), pvt, j);
                    ipvt.swap(pvt, j);
                    dw[pvt] = dw[j];
                    dw[k + pvt] = dw[k + j];
                }
                reduce_positive(k, a1.as_mut(), a2.as_mut(), j, pst2, cs);
                if len > 1 {
                    cs[2 * j] = house(b.as_mut(), j, pos, len);
                }
                for jj in j + 1..k {
                    if dw[jj] != 0.0 {
                        let temp = (1.0 - (b[(jj, pos)].abs() / dw[jj]).powi(2)).max(0.0);
                        let temp2 = 1.0 + 0.05 * temp * (dw[jj] / dw[k + jj]).powi(2);
                        if temp2 == 1.0 {
                            dw[jj] = nrm2(b.as_ref(), jj, pos + 1, len - 1);
                            dw[k + jj] = dw[jj];
                        } else {
                            dw[jj] *= temp.sqrt();
                        }
                    }
                }
                len -= 1;
                pos += 1;
            }
            return Ok((rnk, ipvt));
        } else {
            return Err(indefinite());
        }
    }
    Ok((rnk, ipvt))
}

/// Givens step on row `j`: annihilate `a2[j, 0..len]` into `a1[j, j]`.
fn givens_step(k: usize, a1: &mut MatMut<'_, f64>, a2: &mut MatMut<'_, f64>, cs: &mut [f64], j: usize, len: usize) {
    let alpha2 = if a2.ncols() > 1 {
        let tau2 = house(a2.as_mut(), j, 0, len);
        let alpha2 = a2[(j, 0)];
        a2[(j, 0)] = tau2;
        alpha2
    } else {
        let alpha2 = a2[(j, 0)];
        a2[(j, 0)] = 0.0;
        alpha2
    };
    let (c, s, r) = dlartg(a1[(j, j)], alpha2);
    a1[(j, j)] = r;
    rot_below(a1.as_mut(), j, a2.as_mut(), j, c, s);
    cs[2 * k + 2 * j] = c;
    cs[2 * k + 2 * j + 1] = s;
}

/// Hyperbolic step on row `j`: annihilate `b[j, 0..len]` against `a1[j, j]`.
fn hyper_step(a1: &mut MatMut<'_, f64>, b: &mut MatMut<'_, f64>, cs: &mut [f64], j: usize, len: usize) -> Result<()> {
    let alpha2 = if b.ncols() > 1 {
        let tau2 = house(b.as_mut(), j, 0, len);
        let alpha2 = b[(j, 0)];
        b[(j, 0)] = tau2;
        alpha2
    } else {
        let alpha2 = b[(j, 0)];
        b[(j, 0)] = 0.0;
        alpha2
    };
    let (c, s) = ma02fd(&mut a1[(j, j)], alpha2).map_err(|_| indefinite())?;
    hyp_below(a1.as_mut(), b.as_mut(), j, c, s);
    cs[2 * j] = c;
    cs[2 * j + 1] = s;
    Ok(())
}

/// Column oriented, not deficient generator (the row case runs on transposes).
fn column_alg(
    k: usize,
    nb: usize,
    mut a1: MatMut<'_, f64>,
    mut a2: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    cs: &mut [f64],
) -> Result<()> {
    let col2 = a2.ncols();
    let q = b.ncols();
    let pst2 = if col2 > 0 {
        let nbl = col2.min(nb);
        let mut i = 0;
        if nbl > 0 {
            while i + nbl <= k {
                block_lq(a2.as_mut(), i, nbl, &mut cs[4 * k + i..4 * k + i + nbl]);
                for j in i..i + nbl {
                    givens_step(k, &mut a1, &mut a2, cs, j, col2.min(j - i + 1));
                }
                i += nbl;
            }
        }
        for j in i..k {
            givens_step(k, &mut a1, &mut a2, cs, j, col2);
        }
        5 * k
    } else {
        2 * k
    };
    let nbl = nb.min(q);
    let mut i = 0;
    if nbl > 0 {
        while i + nbl <= k {
            block_lq(b.as_mut(), i, nbl, &mut cs[pst2 + i..pst2 + i + nbl]);
            for j in i..i + nbl {
                hyper_step(&mut a1, &mut b, cs, j, j - i + 1)?;
            }
            i += nbl;
        }
    }
    if q > 0 {
        for j in i..k {
            hyper_step(&mut a1, &mut b, cs, j, q)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    fn make_gen(k: usize, p: usize, q: usize, scale_b: f64) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let a1 = Mat::from_fn(k, k, |i, j| {
            if j <= i {
                ((i * 5 + j * 3) % 7) as f64 * 0.3 + if i == j { 4.0 } else { 0.0 }
            } else {
                0.0
            }
        });
        let a2 = Mat::from_fn(k, p - k, |i, j| ((i * 3 + j * 2) % 5) as f64 * 0.4 - 0.7);
        let b = Mat::from_fn(k, q, |i, j| (((i + 2 * j) % 4) as f64 * 0.5 - 0.6) * scale_b);
        (a1, a2, b)
    }

    fn gram(a1: &Mat<f64>, a2: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
        a1 * a1.transpose() + a2 * a2.transpose() - b * b.transpose()
    }

    fn lower(a: &Mat<f64>) -> Mat<f64> {
        Mat::from_fn(a.nrows(), a.ncols(), |i, j| if j <= i { a[(i, j)] } else { 0.0 })
    }

    #[test]
    fn column_blocked_and_unblocked() {
        for (k, p, q) in [(5, 8, 3), (5, 5, 2), (4, 6, 0), (6, 7, 4)] {
            let (a10, a20, b0) = make_gen(k, p, q, 0.3);
            let want = gram(&a10, &a20, &b0);
            let mut first: Option<Mat<f64>> = None;
            for nb in [0, 1, 2, 3, 10] {
                let (mut a1, mut a2, mut b) = (a10.clone(), a20.clone(), b0.clone());
                let out = mb02cu(Typeg::Column, nb, a1.as_mut(), a2.as_mut(), b.as_mut(), 0.0).unwrap();
                assert_eq!(out.rnk, None);
                assert_eq!(out.cs.len(), if p > k { 6 * k } else { 4 * k });
                let l = lower(&a1);
                assert!((&l * l.transpose() - &want).norm_max() < 1e-11, "k={k} nb={nb}");
                // Positive diagonal: the proper form is the unique Cholesky factor.
                if let Some(f) = &first {
                    assert!((&l - f).norm_max() < 1e-11);
                } else {
                    first = Some(l);
                }
            }
        }
    }

    #[test]
    fn row_is_transpose_of_column() {
        let (a10, a20, b0) = make_gen(5, 8, 3, 0.3);
        for nb in [0, 2] {
            let (mut a1, mut a2, mut b) = (a10.clone(), a20.clone(), b0.clone());
            let oc = mb02cu(Typeg::Column, nb, a1.as_mut(), a2.as_mut(), b.as_mut(), 0.0).unwrap();
            let (mut r1, mut r2, mut rb) =
                (a10.transpose().to_owned(), a20.transpose().to_owned(), b0.transpose().to_owned());
            let or = mb02cu(Typeg::Row, nb, r1.as_mut(), r2.as_mut(), rb.as_mut(), 0.0).unwrap();
            assert_eq!(oc.cs, or.cs);
            assert_eq!(r1, a1.transpose().to_owned());
            assert_eq!(r2, a2.transpose().to_owned());
            assert_eq!(rb, b.transpose().to_owned());
        }
    }

    #[test]
    fn deficient_full_rank_pivoted() {
        for (k, p, q) in [(5, 8, 5), (4, 4, 6)] {
            let (a10, a20, b0) = make_gen(k, p, q, 0.3);
            let g = gram(&a10, &a20, &b0);
            let (mut a1, mut a2, mut b) = (a10.clone(), a20.clone(), b0.clone());
            let out = mb02cu(Typeg::Deficient, 0, a1.as_mut(), a2.as_mut(), b.as_mut(), 1e-10).unwrap();
            assert_eq!(out.rnk, Some(k));
            assert_eq!(out.cs.len(), if p > k { 5 * k } else { 3 * k });
            let l = lower(&a1);
            let want = Mat::from_fn(k, k, |i, j| g[(out.ipvt[i], out.ipvt[j])]);
            assert!((&l * l.transpose() - want).norm_max() < 1e-11);
            let mut sorted = out.ipvt.clone();
            sorted.sort();
            assert_eq!(sorted, (0..k).collect::<Vec<_>>());
        }
    }

    #[test]
    fn deficient_semidefinite_stops() {
        // A = B: zero displacement, every hyperbolic norm is zero.
        let k = 3;
        let a10 = Mat::from_fn(k, k, |i, j| (i + 2 * j) as f64 + 1.0);
        let (mut a1, mut b) = (a10.clone(), a10.clone());
        let mut a2 = Mat::<f64>::zeros(k, 0);
        let out = mb02cu(Typeg::Deficient, 0, a1.as_mut(), a2.as_mut(), b.as_mut(), 1e-8).unwrap();
        assert_eq!(out.rnk, Some(0));
        assert_eq!(out.ipvt.len(), k);
    }

    #[test]
    fn errors() {
        let (mut a1, mut a2, mut b) = make_gen(3, 5, 2, 1.0);
        assert_eq!(
            mb02cu(Typeg::Deficient, 0, a1.as_mut(), a2.as_mut(), b.as_mut(), 0.0),
            Err(Error::IllegalArgument("Q"))
        );
        let mut bad = Mat::<f64>::zeros(3, 2);
        assert_eq!(
            mb02cu(Typeg::Column, 0, bad.as_mut(), a2.as_mut(), b.as_mut(), 0.0),
            Err(Error::IllegalArgument("A1"))
        );
        // Negative part dominates: not positive definite.
        let (mut a1, mut a2, mut b) = make_gen(3, 4, 3, 50.0);
        assert!(matches!(
            mb02cu(Typeg::Column, 0, a1.as_mut(), a2.as_mut(), b.as_mut(), 0.0),
            Err(Error::Computation { info: 1, .. })
        ));
        let (mut e1, mut e2, mut e3) = (Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 0));
        let out = mb02cu(Typeg::Deficient, 0, e1.as_mut(), e2.as_mut(), e3.as_mut(), 0.0).unwrap();
        assert_eq!(out.rnk, Some(0));
    }
}
