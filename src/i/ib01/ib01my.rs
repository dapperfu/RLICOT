//! IB01MY: fast QR (displacement rank) R factor of concatenated block Hankel matrices (SSS-IB01MY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dormqr::dormqr;
use crate::m::ma02::{ma02ed, ma02fd};
use crate::m::mb04::{mb04id, mb04od};
use crate::types::{Side, Trans, Uplo};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};

/// Subspace identification method (Fortran METH).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ib01myMeth {
    /// 'M': MOESP with past inputs and outputs.
    Moesp,
    /// 'N': N4SID.
    N4sid,
}

/// Position of the current data block in sequential processing (Fortran BATCH).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ib01myBatch {
    /// 'F': first block.
    First,
    /// 'I': intermediate block.
    Intermediate,
    /// 'L': last block.
    Last,
    /// 'O': one block only.
    One,
}

/// Whether successive blocks belong to one experiment (Fortran CONCT; unused for `Batch::One`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ib01myConct {
    /// 'C': blocks are connected.
    Connected,
    /// 'N': blocks are independent.
    NotConnected,
}

/// Data kept between calls of a sequential run (the Fortran SAVEd scalars
/// and the preserved leading part of DWORK). Start every run with
/// `Ib01myState::default()` and pass the same value to each call.
#[derive(Clone, Debug)]
pub struct Ib01myState {
    icycle: usize,
    nsmpsm: usize,
    /// Positive generators, (M+L+1)-by-2(M+L)NOBR; the last row keeps the
    /// saved last negative generator in sequential processing.
    gp: Mat<f64>,
    /// Saved "connection" rows: 2NOBR-by-(M+L), `[U Y]`.
    conn: Mat<f64>,
}

impl Default for Ib01myState {
    fn default() -> Self {
        Self { icycle: 1, nsmpsm: 0, gp: Mat::zeros(0, 0), conn: Mat::zeros(0, 0) }
    }
}

const MAXCYC: usize = 100;

fn gemm_tn(dst: MatMut<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>, upd: bool) {
    let acc = if upd { Accum::Add } else { Accum::Replace };
    matmul(dst, acc, a.transpose(), b, 1.0, Par::Seq);
}

/// Householder step on column `c` of the negative generators, then the
/// modified hyperbolic rotation of row `pr` of `gp` against row 0 of `gn`
/// for columns `c+1..`, with pivot `gp[(pr, c)]`.
fn hyp_step(gp: &mut Mat<f64>, gn: &mut Mat<f64>, pr: usize, c: usize, cend: usize) -> Result<()> {
    let nrg = gn.nrows();
    let (mut left, mut right) = gn.as_mut().subcols_mut(0, cend).split_at_col_mut(c + 1);
    let mut col = left.as_mut().col_mut(c);
    let mut alpha = col[0];
    let tau = dlarfg(&mut alpha, col.as_mut().subrows_mut(1, nrg - 1));
    col[0] = 1.0;
    dlarf(Side::Left, col.as_ref(), tau, right.as_mut());
    col[0] = alpha;
    let (cs, sn) = ma02fd(&mut gp[(pr, c)], alpha).map_err(|_| Error::Computation {
        info: 1,
        reason: "the matrix H'*H is not (numerically) positive definite",
    })?;
    for k in c + 1..cend {
        let p = (gp[(pr, k)] - sn * gn[(0, k)]) / cs;
        gp[(pr, k)] = p;
        gn[(0, k)] = -sn * p + cs * gn[(0, k)];
    }
    Ok(())
}

/// Copy `nr`-by-`nc` block at `(r, src)` of `g` to `(r, dst)`.
fn copy_block(g: &mut Mat<f64>, nr: usize, nc: usize, src: usize, dst: usize) {
    for j in 0..nc {
        for i in 0..nr {
            g[(i, dst + j)] = g[(i, src + j)];
        }
    }
}

/// Upper-trapezoid copy of `nr`-by-`nc` block of `g` at column `gc` into `r` at `(r0, r0)`.
fn save_upper(g: &Mat<f64>, gc: usize, nr: usize, nc: usize, r: &mut Mat<f64>, r0: usize) {
    for j in 0..nc {
        for i in 0..nr.min(j + 1) {
            r[(r0 + i, r0 + j)] = g[(i, gc + j)];
        }
    }
}

/// IB01MY: upper triangular factor `R` (2(M+L)NOBR square) of the
/// concatenated block Hankel matrices built from input data `u`
/// (NSMP-by-M, not referenced when it has no columns) and output data `y`
/// (NSMP-by-L), by a fast QR algorithm based on displacement rank.
///
/// Sequential processing: call with `First`, any `Intermediate` and `Last`
/// using the same `state`; `R` is returned (`Some`) only for `Last` and
/// `One`, with the strictly lower triangle zero. The returned flag is
/// IWARN: 1 when 100 cycles passed without the last block.
///
/// Errors: IllegalArgument for NOBR = 0, L = 0, a short NSMP or mismatched
/// row counts; Computation (INFO = 1) when `H'*H` is not numerically
/// positive definite.
///
/// Purpose: Data compression step of subspace identification (IB01MD).
/// Rationale: Generators kept as two (M+L+1)-row matrices; the state struct
/// replaces the Fortran SAVE variables and preserved DWORK.
/// Reference: Req: SSS-IB01MY, plans/20261218_173616_complete-slicot-port.md
pub fn ib01my(
    meth: Ib01myMeth,
    batch: Ib01myBatch,
    conct: Ib01myConct,
    nobr: usize,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    state: &mut Ib01myState,
) -> Result<(Option<Mat<f64>>, i32)> {
    let onebch = batch == Ib01myBatch::One;
    let first = batch == Ib01myBatch::First || onebch;
    let last = batch == Ib01myBatch::Last || onebch;
    let connec = !onebch && conct == Ib01myConct::Connected;
    let moesp = meth == Ib01myMeth::Moesp;
    let m = u.ncols();
    let l = y.ncols();
    let nsmp = y.nrows();
    let (mnobr, lnobr) = (m * nobr, l * nobr);
    let (mmnobr, llnobr) = (2 * mnobr, 2 * lnobr);
    let nobr2 = 2 * nobr;
    let nr = mmnobr + llnobr;
    if first {
        state.icycle = 1;
        state.nsmpsm = 0;
    }
    state.nsmpsm += nsmp;
    let err = if nobr == 0 {
        Some("NOBR")
    } else if l == 0 {
        Some("L")
    } else if nsmp < nobr2 || (last && state.nsmpsm + 1 < nr + nobr2) {
        Some("NSMP")
    } else if m > 0 && u.nrows() != nsmp {
        Some("U")
    } else if !first && (state.gp.nrows() != m + l + 1 || state.gp.ncols() != nr) {
        Some("BATCH")
    } else {
        None
    };
    if let Some(a) = err {
        state.nsmpsm = 0;
        return Err(Error::IllegalArgument(a));
    }

    let nrg = m + l + 1;
    let ns = nsmp + 1 - nobr2; // 1-based NS
    let nsm = ns - 1;
    let upd = !first;
    if first {
        state.gp = Mat::zeros(nrg, nr);
    }
    let gp = &mut state.gp;

    // Connection matrix W = [saved rows; first 2s rows of new data], 4s-by-(M+L).
    let w = if !first && connec {
        let mut w = Mat::<f64>::zeros(2 * nobr2, m + l);
        for j in 0..m + l {
            for i in 0..nobr2 {
                w[(i, j)] = state.conn[(i, j)];
                w[(nobr2 + i, j)] = if j < m { u[(i, j)] } else { y[(i, j - m)] };
            }
        }
        Some(w)
    } else {
        None
    };
    let uu = u.subrows(0, if m > 0 { nsm } else { 0 });
    let yy = y.subrows(0, nsm);
    let ush = |j: usize| u.subrows(j, nsm);
    let ysh = |j: usize| y.subrows(j, nsm);

    if m > 0 {
        // Guu(1,j).
        {
            let mut g = gp.as_mut().submatrix_mut(0, 0, m, m);
            if let Some(w) = &w {
                gemm_tn(g.as_mut(), w.submatrix(0, 0, nobr2, m), w.submatrix(0, 0, nobr2, m), upd);
                gemm_tn(g.as_mut(), uu, uu, true);
            } else {
                gemm_tn(g.as_mut(), uu, uu, upd);
            }
            ma02ed(Uplo::Upper, g)?;
        }
        for j in 1..nobr2 {
            let g = gp.as_mut().submatrix_mut(0, j * m, m, m);
            if let Some(w) = &w {
                let mut g = g;
                gemm_tn(g.as_mut(), w.submatrix(0, 0, nobr2, m), w.submatrix(j, 0, nobr2, m), upd);
                gemm_tn(g, uu, ush(j), true);
            } else {
                gemm_tn(g, uu, ush(j), upd);
            }
        }
        // Guy(1,j).
        for j in 0..nobr2 {
            let g = gp.as_mut().submatrix_mut(0, mmnobr + j * l, m, l);
            if let Some(w) = &w {
                let mut g = g;
                gemm_tn(g.as_mut(), w.submatrix(0, 0, nobr2, m), w.submatrix(j, m, nobr2, l), upd);
                gemm_tn(g, uu, ysh(j), true);
            } else {
                gemm_tn(g, uu, ysh(j), upd);
            }
        }
        // Gyu(1,1) = Guy(1,1)'.
        for j in 0..l {
            for i in 0..m {
                gp[(m + j, i)] = gp[(i, mmnobr + j)];
            }
        }
        // Gyu(1,j).
        for j in 1..nobr2 {
            let g = gp.as_mut().submatrix_mut(m, j * m, l, m);
            if let Some(w) = &w {
                let mut g = g;
                gemm_tn(g.as_mut(), w.submatrix(0, m, nobr2, l), w.submatrix(j, 0, nobr2, m), upd);
                gemm_tn(g, yy, ush(j), true);
            } else {
                gemm_tn(g, yy, ush(j), upd);
            }
        }
    }
    // Gyy(1,j).
    {
        let mut g = gp.as_mut().submatrix_mut(m, mmnobr, l, l);
        if let Some(w) = &w {
            gemm_tn(g.as_mut(), w.submatrix(0, m, nobr2, l), w.submatrix(0, m, nobr2, l), upd);
            gemm_tn(g.as_mut(), yy, yy, true);
        } else {
            gemm_tn(g.as_mut(), yy, yy, upd);
        }
        ma02ed(Uplo::Upper, g)?;
    }
    for j in 1..nobr2 {
        let g = gp.as_mut().submatrix_mut(m, mmnobr + j * l, l, l);
        if let Some(w) = &w {
            let mut g = g;
            gemm_tn(g.as_mut(), w.submatrix(0, m, nobr2, l), w.submatrix(j, m, nobr2, l), upd);
            gemm_tn(g, yy, ysh(j), true);
        } else {
            gemm_tn(g, yy, ysh(j), upd);
        }
    }

    // Last negative generator: [0, u_1..u_{2s-1}, 0, y_1..y_{2s-1}] into row `row` of `g`.
    let neg_last = |g: &mut Mat<f64>, row: usize| {
        for k in 0..nobr2 {
            for c in 0..m {
                g[(row, k * m + c)] = if k == 0 { 0.0 } else { u[(k - 1, c)] };
            }
            for c in 0..l {
                g[(row, mmnobr + k * l + c)] = if k == 0 { 0.0 } else { y[(k - 1, c)] };
            }
        }
    };

    if !last {
        if first {
            neg_last(gp, nrg - 1);
        }
        if connec {
            let mut c = Mat::<f64>::zeros(nobr2, m + l);
            for i in 0..nobr2 {
                for j in 0..m {
                    c[(i, j)] = u[(ns - 1 + i, j)];
                }
                for j in 0..l {
                    c[(i, m + j)] = y[(ns - 1 + i, j)];
                }
            }
            state.conn = c;
        }
        state.icycle += 1;
        let iwarn = if state.icycle > MAXCYC { 1 } else { 0 };
        return Ok((None, iwarn));
    }

    // Scale the first M+L positive generators and set the negative ones.
    let mut gn = Mat::<f64>::zeros(nrg, nr);
    let mut dg: Vec<f64> = (0..m).map(|i| gp[(i, i)]).chain((0..l).map(|i| gp[(m + i, mmnobr + i)])).collect();
    let mut order = Vec::with_capacity(m + l);
    for _ in 0..m + l {
        let mut im = 0;
        for k in 1..m + l {
            if dg[k].abs() > dg[im].abs() {
                im = k;
            }
        }
        order.push(im);
        dg[im] = 0.0;
    }
    for i in 0..m + l {
        let r = order[i];
        let col = if r < m { r } else { mmnobr - m + r };
        let beta = gp[(r, col)].abs().sqrt();
        if beta == 0.0 {
            return Err(Error::Computation { info: 1, reason: "the matrix H'*H is not (numerically) positive definite" });
        }
        for k in 0..nr {
            gp[(r, k)] /= beta;
            gn[(r, k)] = gp[(r, k)];
        }
        gp[(r, col)] = beta;
        gn[(r, col)] = 0.0;
        for &o in &order[i + 1..] {
            gp[(o, col)] = 0.0;
        }
    }
    // Last two generators.
    if first {
        neg_last(&mut gn, nrg - 1);
    } else {
        for k in 0..nr {
            gn[(nrg - 1, k)] = gp[(nrg - 1, k)];
        }
    }
    for k in 0..nobr2 {
        for c in 0..m {
            gp[(nrg - 1, k * m + c)] = u[(ns - 1 + k, c)];
        }
        for c in 0..l {
            gp[(nrg - 1, mmnobr + k * l + c)] = y[(ns - 1 + k, c)];
        }
    }

    let mut r = Mat::<f64>::zeros(nr, nr);
    let ipgc = mmnobr;
    if m > 0 {
        // Input part of the generators.
        {
            let (mut a, c) = gp.as_mut().split_at_col_mut(m);
            let tau = dgeqrf(a.as_mut());
            dormqr(Side::Left, Trans::Yes, a.as_ref(), &tau, c);
        }
        for j in 0..m {
            hyp_step(gp, &mut gn, j, j, nr)?;
        }
        save_upper(gp, 0, m, nr, &mut r, 0);
        shift_input(gp, m, l, nobr2, mmnobr, nr, m);
        let mut icol = m;
        for _k in 1..nobr2 {
            {
                let sub = gp.as_mut().subcols_mut(icol, nr - icol);
                let (rr, b, a, c) = sub.split_at_mut(m, m);
                mb04od(Uplo::Lower, rr, a, b, c)?;
            }
            for j in 0..m {
                hyp_step(gp, &mut gn, j, icol + j, nr)?;
            }
            save_upper(gp, icol, m, nr - icol, &mut r, icol);
            icol += m;
            shift_input(gp, m, l, nobr2, mmnobr, nr, icol);
        }
    }
    // Output part of the generators.
    {
        let (mut a, c) = gp.as_mut().subcols_mut(ipgc, llnobr).split_at_col_mut(l);
        let tau = dgeqrf(a.as_mut());
        dormqr(Side::Left, Trans::Yes, a.as_ref(), &tau, c);
    }
    for j in 0..l {
        hyp_step(gp, &mut gn, j, mmnobr + j, nr)?;
    }
    save_upper(gp, mmnobr, l, llnobr, &mut r, mmnobr);
    shift_y(gp, l, l, nr, mmnobr + l);
    let mut icol = l;
    for _k in 1..nobr2 {
        {
            let sub = gp.as_mut().subcols_mut(mmnobr + icol, llnobr - icol);
            let (rr, b, a, c) = sub.split_at_mut(l, l);
            mb04od(Uplo::Lower, rr, a, b, c)?;
        }
        for j in 0..l {
            hyp_step(gp, &mut gn, j, mmnobr + icol + j, nr)?;
        }
        save_upper(gp, mmnobr + icol, l, llnobr - icol, &mut r, mmnobr + icol);
        shift_y(gp, l, l, nr, mmnobr + icol);
        icol += l;
    }

    if moesp && m > 0 {
        // Interchange past and future input parts, then re-triangularize.
        for j in 0..mnobr {
            for i in 0..=j {
                let t = r[(i, j)];
                r[(i, j)] = r[(i, mnobr + j)];
                r[(i, mnobr + j)] = t;
            }
            for i in j + 1..j + 1 + mnobr {
                r[(i, j)] = r[(i, mnobr + j)];
            }
            for i in j + 1..mmnobr {
                r[(i, mnobr + j)] = 0.0;
            }
        }
        let (a, b) = r.as_mut().subrows_mut(0, mmnobr).split_at_col_mut(mmnobr);
        mb04id(mnobr - 1, a, b)?;
        for j in 0..nr {
            for i in j + 1..nr {
                r[(i, j)] = 0.0;
            }
        }
    }
    let _ = lnobr;
    state.nsmpsm = 0;
    state.icycle = 1;
    Ok((Some(r), 0))
}

/// Shift the block columns of the U part (rows 0..M) right by M down to
/// column `lo`, the Y part right by L, and zero the first Y block (rows 0..M).
fn shift_input(gp: &mut Mat<f64>, m: usize, l: usize, _nobr2: usize, mmnobr: usize, nr: usize, lo: usize) {
    let mut c = mmnobr - m;
    while c >= lo && c >= m {
        copy_block(gp, m, m, c - m, c);
        c -= m;
    }
    shift_y(gp, m, l, nr, mmnobr + l);
    for j in 0..l {
        for i in 0..m {
            gp[(i, mmnobr + j)] = 0.0;
        }
    }
}

/// Shift `nrow`-by-L blocks of the Y part right by L, for destination columns `nr-l` down to `lo`.
fn shift_y(gp: &mut Mat<f64>, nrow: usize, l: usize, nr: usize, lo: usize) {
    let mut c = nr - l;
    while c >= lo {
        copy_block(gp, nrow, l, c - l, c);
        if c < l {
            break;
        }
        c -= l;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(t: usize, m: usize, l: usize, seed: usize) -> (Mat<f64>, Mat<f64>) {
        let f = |k: usize| (((k * 7919 + seed * 104729) % 1009) as f64 / 1009.0 - 0.5) * 2.0;
        let u = Mat::from_fn(t, m, |i, j| f(i * 13 + j * 5 + 1));
        let y = Mat::from_fn(t, l, |i, j| f(i * 17 + j * 3 + 7000) + 0.3 * f(i + 11));
        (u, y)
    }

    /// Block Hankel H = [U_{1,2s} Y_{1,2s}] (N4SID column order).
    fn hankel(u: MatRef<'_, f64>, y: MatRef<'_, f64>, nobr: usize) -> Mat<f64> {
        let (m, l) = (u.ncols(), y.ncols());
        let nrows = y.nrows() + 1 - 2 * nobr;
        Mat::from_fn(nrows, 2 * nobr * (m + l), |k, c| {
            if c < 2 * nobr * m {
                u[(k + c / m, c % m)]
            } else {
                let c = c - 2 * nobr * m;
                y[(k + c / l, c % l)]
            }
        })
    }

    fn gram(a: MatRef<'_, f64>) -> Mat<f64> {
        a.transpose() * a
    }

    fn close(a: &Mat<f64>, b: &Mat<f64>) {
        let scale = b.norm_max();
        assert!((a - b).norm_max() <= 1e-10 * scale, "diff {}", (a - b).norm_max());
    }

    fn moesp_perm(g: &Mat<f64>, mnobr: usize) -> Mat<f64> {
        let n = g.nrows();
        let p = |i: usize| if i < mnobr { i + mnobr } else if i < 2 * mnobr { i - mnobr } else { i };
        Mat::from_fn(n, n, |i, j| g[(p(i), p(j))])
    }

    #[test]
    fn one_batch_n4sid_and_moesp() {
        let (nobr, m, l, t) = (3, 2, 2, 60);
        let (u, y) = data(t, m, l, 1);
        let g = gram(hankel(u.as_ref(), y.as_ref(), nobr).as_ref());
        let mut st = Ib01myState::default();
        let (r, iw) = ib01my(Ib01myMeth::N4sid, Ib01myBatch::One, Ib01myConct::NotConnected, nobr, u.as_ref(), y.as_ref(), &mut st).unwrap();
        let r = r.unwrap();
        assert_eq!(iw, 0);
        close(&gram(r.as_ref()), &g);
        let (r, _) = ib01my(Ib01myMeth::Moesp, Ib01myBatch::One, Ib01myConct::NotConnected, nobr, u.as_ref(), y.as_ref(), &mut st).unwrap();
        close(&gram(r.unwrap().as_ref()), &moesp_perm(&g, m * nobr));
    }

    #[test]
    fn no_inputs() {
        let (nobr, l, t) = (2, 2, 40);
        let (_, y) = data(t, 0, l, 2);
        let u = Mat::<f64>::zeros(0, 0);
        let g = gram(hankel(u.as_ref(), y.as_ref(), nobr).as_ref());
        let mut st = Ib01myState::default();
        let (r, _) = ib01my(Ib01myMeth::Moesp, Ib01myBatch::One, Ib01myConct::NotConnected, nobr, u.as_ref(), y.as_ref(), &mut st).unwrap();
        close(&gram(r.unwrap().as_ref()), &g);
    }

    #[test]
    fn sequential_connected_and_not() {
        let (nobr, m, l, t) = (2, 1, 2, 60);
        let (u, y) = data(t, m, l, 3);
        let g = gram(hankel(u.as_ref(), y.as_ref(), nobr).as_ref());
        let cuts = [0, 20, 37, 60];
        let mut st = Ib01myState::default();
        let mut r = None;
        for k in 0..3 {
            let b = [Ib01myBatch::First, Ib01myBatch::Intermediate, Ib01myBatch::Last][k];
            let (a, z) = (cuts[k], cuts[k + 1] - cuts[k]);
            r = ib01my(Ib01myMeth::N4sid, b, Ib01myConct::Connected, nobr, u.subrows(a, z), y.subrows(a, z), &mut st).unwrap().0;
            assert_eq!(r.is_some(), k == 2);
        }
        close(&gram(r.take().unwrap().as_ref()), &g);
        // Not connected: the displacement corrections use only the first and
        // last blocks (as in the Fortran), so the result is not a plain sum of
        // block Gram matrices; the first block row of R'R is the sum of the
        // per-block correlations over NSM rows (NS rows for the last block).
        let mut gs = Mat::<f64>::zeros(g.nrows(), g.ncols());
        for k in 0..3 {
            let (a, z) = (cuts[k], cuts[k + 1] - cuts[k]);
            let h = hankel(u.subrows(a, z), y.subrows(a, z), nobr);
            gs += gram(h.subrows(0, z + usize::from(k == 2) - 2 * nobr).as_ref());
            let b = [Ib01myBatch::First, Ib01myBatch::Intermediate, Ib01myBatch::Last][k];
            r = ib01my(Ib01myMeth::N4sid, b, Ib01myConct::NotConnected, nobr, u.subrows(a, z), y.subrows(a, z), &mut st).unwrap().0;
        }
        let rr = gram(r.unwrap().as_ref());
        close(&rr.subrows(0, m).to_owned(), &gs.subrows(0, m).to_owned());
    }

    #[test]
    fn errors() {
        let (u, y) = data(10, 1, 1, 4);
        let mut st = Ib01myState::default();
        let one = Ib01myBatch::One;
        let nc = Ib01myConct::NotConnected;
        assert!(matches!(ib01my(Ib01myMeth::N4sid, one, nc, 0, u.as_ref(), y.as_ref(), &mut st), Err(Error::IllegalArgument("NOBR"))));
        assert!(matches!(ib01my(Ib01myMeth::N4sid, one, nc, 3, u.as_ref(), y.as_ref(), &mut st), Err(Error::IllegalArgument("NSMP"))));
        assert!(matches!(ib01my(Ib01myMeth::N4sid, one, nc, 1, u.subrows(0, 5), y.as_ref(), &mut st), Err(Error::IllegalArgument("U"))));
        let z = Mat::<f64>::zeros(10, 1);
        assert!(matches!(ib01my(Ib01myMeth::N4sid, one, nc, 1, z.as_ref(), z.as_ref(), &mut st), Err(Error::Computation { info: 1, .. })));
    }
}
