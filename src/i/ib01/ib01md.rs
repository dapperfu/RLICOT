//! IB01MD: upper triangular factor R of the concatenated block Hankel
//! matrices built from input-output data, optionally processed
//! sequentially (SSS-IB01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::i::ib01::{ib01my, Ib01myBatch, Ib01myConct, Ib01myMeth, Ib01myState, Meth};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dpotrf::dpotrf;
use crate::m::mb04::mb04od;
use crate::types::Uplo;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};

/// Algorithm used to compute R (Fortran ALG).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01mdAlg {
    /// 'C': Cholesky factorization of the correlation matrix.
    Cholesky,
    /// 'F': fast QR algorithm (IB01MY).
    FastQr,
    /// 'Q': QR factorization of the data matrix.
    Qr,
}

/// Data kept between the calls of a sequential run (the Fortran SAVEd
/// scalars and the preserved part of DWORK). Start a run with
/// `Ib01mdState::default()` and pass the same value to each call.
#[derive(Clone, Debug)]
pub struct Ib01mdState {
    icycle: usize,
    nsmpsm: usize,
    /// Last `2*NOBR-1` rows of `[U Y]` of the previous block (connected data).
    saved: Mat<f64>,
    my: Ib01myState,
}

impl Default for Ib01mdState {
    fn default() -> Self {
        Self { icycle: 1, nsmpsm: 0, saved: Mat::zeros(0, 0), my: Ib01myState::default() }
    }
}

const MAXCYC: usize = 100;

/// `dst = a^T b` (`upd == false`) or `dst += a^T b`.
fn gemm_tn(dst: MatMut<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>, upd: bool) {
    let acc = if upd { Accum::Add } else { Accum::Replace };
    matmul(dst, acc, a.transpose(), b, 1.0, Par::Seq);
}

/// Upper triangle of `dst` = `a^T a` (`upd == false`) or `+= a^T a`.
fn syrk_tn(mut dst: MatMut<'_, f64>, a: MatRef<'_, f64>, upd: bool) {
    let n = a.ncols();
    let mut p = Mat::<f64>::zeros(n, n);
    matmul(p.as_mut(), Accum::Replace, a.transpose(), a, 1.0, Par::Seq);
    for j in 0..n {
        for i in 0..=j {
            dst[(i, j)] = if upd { dst[(i, j)] + p[(i, j)] } else { p[(i, j)] };
        }
    }
}

/// `r[(r0+k, c0)] (+)= r[(k, c1)]` for `k < len`, element by element (DCOPY / DAXPY with alpha = +-1).
fn col_axpy(r: &mut MatMut<'_, f64>, len: usize, alpha: f64, src_r: usize, src_c: usize, dst_r: usize, dst_c: usize, copy: bool) {
    for k in 0..len {
        let v = r[(src_r + k, src_c)];
        r[(dst_r + k, dst_c)] = if copy { v } else { r[(dst_r + k, dst_c)] + alpha * v };
    }
}

/// Block Hankel data matrix of IB01MD for the QR algorithm, built from the
/// data sequences `zu` (rows-by-M) and `zy` (rows-by-L).
fn hankel(moesp: bool, nobr: usize, zu: MatRef<'_, f64>, zy: MatRef<'_, f64>) -> Mat<f64> {
    let (m, l) = (zu.ncols(), zy.ncols());
    let nobr2 = 2 * nobr;
    let ns = zy.nrows() + 1 - nobr2;
    let (mnobr, mmnobr) = (m * nobr, 2 * m * nobr);
    let nr = mmnobr + l * nobr2;
    let mut h = Mat::<f64>::zeros(ns, nr);
    for i in 0..nobr2 {
        // Column block of the input part fed by row offset i.
        let cb = if moesp { if i >= nobr { (i - nobr) * m } else { mnobr + i * m } } else { i * m };
        for c in 0..m {
            for k in 0..ns {
                h[(k, cb + c)] = zu[(i + k, c)];
            }
        }
        for c in 0..l {
            for k in 0..ns {
                h[(k, mmnobr + i * l + c)] = zy[(i + k, c)];
            }
        }
    }
    h
}

/// IB01MD: computes the upper triangular factor `R` (`2(M+L)NOBR` square)
/// of the concatenated block Hankel matrices built from the input data `u`
/// (NSMP-by-M; M may be 0) and output data `y` (NSMP-by-L).
///
/// `r` must be `2(M+L)NOBR` square. For sequential processing (`batch`
/// First / Intermediate / Last) pass the same `r` and `state` to every
/// call; `conct` is ignored for `Ib01myBatch::One`. On the last block the
/// upper triangle of `r` holds R (for MOESP with the input block columns
/// reordered as in the Fortran routine); the strictly lower part is
/// unspecified. Returns IWARN: 1 after 100 cycles without the last block,
/// 2 when the Cholesky or fast QR algorithm failed on a single block and
/// the QR algorithm was used instead.
///
/// Errors: IllegalArgument for NOBR = 0, L = 0, short NSMP, mismatched
/// dimensions; Computation (INFO = 1) when the Cholesky or fast QR
/// algorithm fails in sequential processing.
///
/// Purpose: Data compression step of subspace identification.
/// Rationale: The QR algorithm always uses one cycle (no workspace limit);
/// the state struct replaces the Fortran SAVE variables and kept DWORK.
/// Assumptions: For the QR algorithm the Fortran result with a large LDWORK.
/// Reference: Req: SSS-IB01MD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01md(
    meth: Meth,
    alg: Ib01mdAlg,
    batch: Ib01myBatch,
    conct: Ib01myConct,
    nobr: usize,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    mut r: MatMut<'_, f64>,
    state: &mut Ib01mdState,
) -> Result<i32> {
    let moesp = meth == Meth::Moesp;
    let onebch = batch == Ib01myBatch::One;
    let first = batch == Ib01myBatch::First || onebch;
    let last = batch == Ib01myBatch::Last || onebch;
    let connec = !onebch && conct == Ib01myConct::Connected;
    let m = u.ncols();
    let l = y.ncols();
    let nsmp = y.nrows();
    let mnobr = m * nobr;
    let lnobr = l * nobr;
    let lmnobr = lnobr + mnobr;
    let mmnobr = 2 * mnobr;
    let nobr21 = (2 * nobr).saturating_sub(1);
    let nobr2 = 2 * nobr;
    let nr = 2 * lmnobr;
    if first {
        state.icycle = 1;
        state.nsmpsm = 0;
    }
    state.nsmpsm += nsmp;
    if nobr == 0 {
        return Err(Error::IllegalArgument("NOBR"));
    }
    if l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    if nsmp < nobr2 || (last && state.nsmpsm < nr + nobr21) {
        return Err(Error::IllegalArgument("NSMP"));
    }
    if m > 0 && u.nrows() != nsmp {
        return Err(Error::IllegalArgument("U"));
    }
    if r.nrows() != nr || r.ncols() != nr {
        return Err(Error::IllegalArgument("R"));
    }
    if !first && connec && alg != Ib01mdAlg::FastQr && state.saved.shape() != (nobr21, m + l) {
        return Err(Error::IllegalArgument("BATCH"));
    }
    let mut iwarn = 0;
    let mut qralg = alg == Ib01mdAlg::Qr;

    if alg == Ib01mdAlg::Cholesky {
        let ns = nsmp - nobr21;
        let upd = !first;
        // Connection matrix W = [saved rows; first 2NOBR-1 rows of new data].
        let w = if !first && connec {
            let mut w = Mat::<f64>::zeros(2 * nobr21, m + l);
            for j in 0..m + l {
                for i in 0..nobr21 {
                    w[(i, j)] = state.saved[(i, j)];
                    w[(nobr21 + i, j)] = if j < m { u[(i, j)] } else { y[(i, j - m)] };
                }
            }
            Some(w)
        } else {
            None
        };
        // Rows used in the down-dating terms: previous data when connected.
        let pu = |i: usize, c: usize| match &w {
            Some(w) => w[(i, c)],
            None => u[(i, c)],
        };
        let py = |i: usize, c: usize| match &w {
            Some(w) => w[(i, m + c)],
            None => y[(i, c)],
        };
        let ii = mmnobr - m;
        if m > 0 {
            if !first {
                for c in (0..nobr21 * m).rev() {
                    col_axpy(&mut r, c + 1, -1.0, 0, c, m, m + c, false);
                }
            }
            if let Some(w) = &w {
                syrk_tn(r.as_mut().submatrix_mut(0, 0, m, m), w.as_ref().submatrix(0, 0, nobr21, m), upd);
            }
            syrk_tn(r.as_mut().submatrix_mut(0, 0, m, m), u.submatrix(0, 0, ns, m), upd || w.is_some());
            let mut jd = 0;
            for j in 2..=nobr2 {
                jd += m;
                let mut id = m;
                if let Some(w) = &w {
                    gemm_tn(
                        r.as_mut().submatrix_mut(0, jd, m, m),
                        w.as_ref().submatrix(0, 0, nobr21, m),
                        w.as_ref().submatrix(j - 1, 0, nobr21, m),
                        upd,
                    );
                    gemm_tn(r.as_mut().submatrix_mut(0, jd, m, m), u.submatrix(0, 0, ns, m), u.submatrix(j - 1, 0, ns, m), true);
                } else {
                    gemm_tn(r.as_mut().submatrix_mut(0, jd, m, m), u.submatrix(0, 0, ns, m), u.submatrix(j - 1, 0, ns, m), upd);
                }
                for i in jd - m..jd {
                    col_axpy(&mut r, i + 1, 1.0, 0, i, m, m + i, first);
                }
                for i in 2..j {
                    for b in 0..m {
                        for a in 0..m {
                            r[(id + a, jd + b)] += u[(ns + i - 2, a)] * u[(ns + j - 2, b)];
                        }
                    }
                    for b in 0..m {
                        for a in 0..m {
                            r[(id + a, jd + b)] += -pu(i - 2, a) * pu(j - 2, b);
                        }
                    }
                    id += m;
                }
                for i in 1..=m {
                    let al = u[(ns + j - 2, i - 1)];
                    for k in 0..i {
                        r[(jd + k, jd + i - 1)] += al * u[(ns + j - 2, k)];
                    }
                    let al = -pu(j - 2, i - 1);
                    for k in 0..i {
                        r[(jd + k, jd + i - 1)] += al * pu(j - 2, k);
                    }
                }
            }
            if last && moesp {
                let t = r[(0, 0)];
                r[(0, 0)] = r[(mnobr, mnobr)];
                r[(mnobr, mnobr)] = t;
                for j in 2..=mnobr {
                    for k in 0..j {
                        let t = r[(k, j - 1)];
                        r[(k, j - 1)] = r[(mnobr + k, mnobr + j - 1)];
                        r[(mnobr + k, mnobr + j - 1)] = t;
                    }
                    for k in 0..j - 1 {
                        let t = r[(k, mnobr + j - 1)];
                        r[(k, mnobr + j - 1)] = r[(j - 1, mnobr + k)];
                        r[(j - 1, mnobr + k)] = t;
                    }
                }
            }
            if !first {
                for i in (mmnobr..nr - l).rev() {
                    col_axpy(&mut r, ii, -1.0, 0, i, m, l + i, false);
                }
            }
            for i in 0..nobr2 {
                let dst = r.as_mut().submatrix_mut(i * m, mmnobr, m, l);
                if let Some(w) = &w {
                    gemm_tn(dst, w.as_ref().submatrix(i, 0, nobr21, m), w.as_ref().submatrix(0, m, nobr21, l), upd);
                    gemm_tn(r.as_mut().submatrix_mut(i * m, mmnobr, m, l), u.submatrix(i, 0, ns, m), y.submatrix(0, 0, ns, l), true);
                } else {
                    gemm_tn(dst, u.submatrix(i, 0, ns, m), y.submatrix(0, 0, ns, l), upd);
                }
            }
            let mut jd = mmnobr;
            for j in 2..=nobr2 {
                jd += l;
                let mut id = m;
                if let Some(w) = &w {
                    gemm_tn(
                        r.as_mut().submatrix_mut(0, jd, m, l),
                        w.as_ref().submatrix(0, 0, nobr21, m),
                        w.as_ref().submatrix(j - 1, m, nobr21, l),
                        upd,
                    );
                    gemm_tn(r.as_mut().submatrix_mut(0, jd, m, l), u.submatrix(0, 0, ns, m), y.submatrix(j - 1, 0, ns, l), true);
                } else {
                    gemm_tn(r.as_mut().submatrix_mut(0, jd, m, l), u.submatrix(0, 0, ns, m), y.submatrix(j - 1, 0, ns, l), upd);
                }
                for i in jd - l..jd {
                    col_axpy(&mut r, ii, 1.0, 0, i, m, l + i, first);
                }
                for i in 2..=nobr2 {
                    for b in 0..l {
                        for a in 0..m {
                            r[(id + a, jd + b)] += u[(ns + i - 2, a)] * y[(ns + j - 2, b)];
                        }
                    }
                    for b in 0..l {
                        for a in 0..m {
                            r[(id + a, jd + b)] += -pu(i - 2, a) * py(j - 2, b);
                        }
                    }
                    id += m;
                }
            }
            if last && moesp {
                for j in mmnobr..nr {
                    for k in 0..mnobr {
                        let t = r[(k, j)];
                        r[(k, j)] = r[(mnobr + k, j)];
                        r[(mnobr + k, j)] = t;
                    }
                }
            }
        }
        let mut jd = mmnobr;
        if !first {
            for i in (mmnobr..nr - l).rev() {
                col_axpy(&mut r, i - mmnobr + 1, -1.0, jd, i, jd + l, l + i, false);
            }
        }
        if let Some(w) = &w {
            syrk_tn(r.as_mut().submatrix_mut(jd, jd, l, l), w.as_ref().submatrix(0, m, nobr21, l), upd);
        }
        syrk_tn(r.as_mut().submatrix_mut(jd, jd, l, l), y.submatrix(0, 0, ns, l), upd || w.is_some());
        for j in 2..=nobr2 {
            jd += l;
            let mut id = mmnobr + l;
            if let Some(w) = &w {
                gemm_tn(
                    r.as_mut().submatrix_mut(mmnobr, jd, l, l),
                    w.as_ref().submatrix(0, m, nobr21, l),
                    w.as_ref().submatrix(j - 1, m, nobr21, l),
                    upd,
                );
                gemm_tn(r.as_mut().submatrix_mut(mmnobr, jd, l, l), y.submatrix(0, 0, ns, l), y.submatrix(j - 1, 0, ns, l), true);
            } else {
                gemm_tn(r.as_mut().submatrix_mut(mmnobr, jd, l, l), y.submatrix(0, 0, ns, l), y.submatrix(j - 1, 0, ns, l), upd);
            }
            for i in jd - l..jd {
                col_axpy(&mut r, i - mmnobr + 1, 1.0, mmnobr, i, mmnobr + l, l + i, first);
            }
            for i in 2..j {
                for b in 0..l {
                    for a in 0..l {
                        r[(id + a, jd + b)] += y[(ns + i - 2, a)] * y[(ns + j - 2, b)];
                    }
                }
                for b in 0..l {
                    for a in 0..l {
                        r[(id + a, jd + b)] += -py(i - 2, a) * py(j - 2, b);
                    }
                }
                id += l;
            }
            for i in 1..=l {
                let al = y[(ns + j - 2, i - 1)];
                for k in 0..i {
                    r[(jd + k, jd + i - 1)] += al * y[(ns + j - 2, k)];
                }
                let al = -py(j - 2, i - 1);
                for k in 0..i {
                    r[(jd + k, jd + i - 1)] += al * py(j - 2, k);
                }
            }
        }
        if !last {
            if connec {
                state.saved = save_tail(u, y, ns, nobr21);
            }
            state.icycle += 1;
            if state.icycle > MAXCYC {
                iwarn = 1;
            }
            return Ok(iwarn);
        }
        if dpotrf(Uplo::Upper, r.as_mut()).is_err() {
            if onebch {
                qralg = true;
                iwarn = 2;
            } else {
                return Err(Error::Computation { info: 1, reason: "the correlation matrix is not positive definite" });
            }
        }
    } else if alg == Ib01mdAlg::FastQr {
        let mmeth = if moesp { Ib01myMeth::Moesp } else { Ib01myMeth::N4sid };
        match ib01my(mmeth, batch, conct, nobr, u, y, &mut state.my) {
            Ok((Some(rr), w)) => {
                r.copy_from(rr.as_ref());
                iwarn = w;
            }
            Ok((None, w)) => return Ok(w),
            Err(Error::Computation { .. }) if onebch => {
                qralg = true;
                iwarn = 2;
            }
            Err(Error::Computation { .. }) => {
                return Err(Error::Computation { info: 1, reason: "the fast QR algorithm failed" });
            }
            Err(e) => return Err(e),
        }
    }

    if qralg {
        // Data sequence: saved rows of the previous block followed by the new data.
        let h = if !first && connec {
            let mut zu = Mat::<f64>::zeros(nobr21 + nsmp, m);
            let mut zy = Mat::<f64>::zeros(nobr21 + nsmp, l);
            for i in 0..nobr21 {
                for c in 0..m {
                    zu[(i, c)] = state.saved[(i, c)];
                }
                for c in 0..l {
                    zy[(i, c)] = state.saved[(i, m + c)];
                }
            }
            zu.as_mut().subrows_mut(nobr21, nsmp).copy_from(u.subcols(0, m));
            zy.as_mut().subrows_mut(nobr21, nsmp).copy_from(y);
            hankel(moesp, nobr, zu.as_ref(), zy.as_ref())
        } else {
            hankel(moesp, nobr, u, y)
        };
        let ns = h.nrows();
        let mut h = h;
        if first {
            dgeqrf(h.as_mut());
            for j in 0..nr {
                for i in 0..ns.min(nr).min(j + 1) {
                    r[(i, j)] = h[(i, j)];
                }
            }
            if ns < nr {
                for j in ns..nr {
                    for i in ns..=j {
                        r[(i, j)] = 0.0;
                    }
                }
            }
        } else {
            let mut db = Mat::<f64>::zeros(nr, 0);
            let mut dc = Mat::<f64>::zeros(ns, 0);
            mb04od(Uplo::Lower, r.as_mut(), h.as_mut(), db.as_mut(), dc.as_mut())?;
        }
        if !last {
            if connec {
                state.saved = save_tail(u, y, nsmp - nobr21, nobr21);
            }
            state.icycle += 1;
            if state.icycle <= MAXCYC {
                return Ok(iwarn);
            }
            iwarn = 1;
            state.icycle = 1;
        }
    }
    if last {
        state.icycle = 1;
        state.nsmpsm = 0;
    }
    Ok(iwarn)
}

/// Rows `start..start+n` of `[U Y]`.
fn save_tail(u: MatRef<'_, f64>, y: MatRef<'_, f64>, start: usize, n: usize) -> Mat<f64> {
    let (m, l) = (u.ncols(), y.ncols());
    Mat::from_fn(n, m + l, |i, j| if j < m { u[(start + i, j)] } else { y[(start + i, j - m)] })
}
