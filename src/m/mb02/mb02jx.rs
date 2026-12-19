//! MB02JX: low rank QR factorization with column pivoting of a block
//! Toeplitz matrix by the generalized Schur algorithm (SSS-MB02JX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgeqp3::dgeqp3;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dnrm2::dnrm2;
use crate::la::dorgqr::dorgqr;
use crate::la::level2::dtrmv;
use crate::m::mb02::{mb02cu, mb02cv, mb02kd, JdJob, Ldblk, Struct, TypeG, Typeg};
use crate::types::{Diag, Trans, Uplo};
use faer::{Col, Mat, MatMut, MatRef};

/// Output of [`mb02jx`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mb02jx {
    /// Numerical rank of T (number of columns of Q and R).
    pub rnk: usize,
    /// `m*k`-by-`rnk` factor Q (`None` for `JdJob::R`).
    pub q: Option<Mat<f64>>,
    /// `n*l`-by-`rnk` lower trapezoidal factor R.
    pub r: Mat<f64>,
    /// Column pivoting, 0-based: column `j` of `T P` is column `jpvt[j]` of T
    /// (length `min(m*k, n*l)`).
    pub jpvt: Vec<usize>,
    /// Diagonal and offdiagonal tolerances used (Fortran DWORK(2), DWORK(3)).
    pub tol1: f64,
    pub tol2: f64,
}

/// Column-major array addressed 1-based, standing in for a Fortran array or
/// for the Fortran DWORK regions that MB02JX addresses by linear offsets.
#[derive(Clone, Copy)]
struct Fl {
    p: *mut f64,
    ld: usize,
}

impl Fl {
    fn new(m: &mut Mat<f64>) -> Fl {
        Fl { p: m.as_ptr_mut(), ld: m.col_stride() as usize }
    }
    /// Pointer to entry `(i, j)`, 1-based.
    fn ix(self, i: usize, j: usize) -> *mut f64 {
        self.p.wrapping_add((i - 1) + (j - 1) * self.ld)
    }
    /// Pointer to the 1-based linear offset `off`.
    fn lin(self, off: usize) -> *mut f64 {
        self.p.wrapping_add(off - 1)
    }
    fn get(self, i: usize, j: usize) -> f64 {
        unsafe { *self.ix(i, j) }
    }
    fn set(self, i: usize, j: usize, v: f64) {
        unsafe { *self.ix(i, j) = v }
    }
    fn getl(self, off: usize) -> f64 {
        unsafe { *self.lin(off) }
    }
    /// `nr x nc` view whose (1,1) entry is at `ptr`.
    ///
    /// Safety: the caller keeps simultaneously live views on disjoint entries,
    /// all inside the allocation, as the Fortran argument lists do.
    unsafe fn view<'a>(self, ptr: *mut f64, nr: usize, nc: usize) -> MatMut<'a, f64> {
        unsafe { MatMut::from_raw_parts_mut(ptr, nr, nc, 1, self.ld as isize) }
    }
    unsafe fn view_ref<'a>(self, ptr: *mut f64, nr: usize, nc: usize) -> MatRef<'a, f64> {
        unsafe { MatRef::from_raw_parts(ptr as *const f64, nr, nc, 1, self.ld as isize) }
    }
}

/// Upper `rrnk`-row trapezoid of the `MK x L` QR factor, transposed into
/// `R(1:L, 1:rrnk)` (MA02AD 'Upper' on the leading `rrnk` rows).
fn upper_transposed(qr: MatRef<'_, f64>, rrnk: usize, r: Fl) {
    for j in 1..=qr.ncols() {
        for i in 1..=j.min(rrnk) {
            r.set(j, i, qr[(i - 1, j - 1)]);
        }
    }
}

/// MB02JX: `T P = Q R^T` with `T` the `m*k`-by-`n*l` block Toeplitz matrix
/// given by its first block column `tc` (`m*k`-by-`l`) and the rest of its
/// first block row `tr` (`k`-by-`(n-1)*l`); `Q` has `rnk` orthonormal columns
/// and `R` is lower trapezoidal, `rnk` the numerical rank of T.
/// `tol1 < 0` / `tol2 < 0` select the default diagonal / offdiagonal tolerances.
///
/// Purpose: Rank-revealing factorization of block Toeplitz matrices.
/// Rationale: Faithful port of the generalized Schur algorithm (MB02CU / MB02CV)
/// with the Fortran DWORK regions kept as flat arrays addressed by offsets, so
/// rank decisions and pivots match the Fortran.
/// Constraints: Errors `Computation(1)` (negative generator dominates) and
/// `Computation(2)` (inconsistent offdiagonal elements), as INFO = 1, 2.
/// Reference: Req: SSS-MB02JX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02jx(
    job: JdJob,
    k: usize,
    l: usize,
    m: usize,
    n: usize,
    tc: MatRef<'_, f64>,
    tr: MatRef<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Mb02jx> {
    let compq = job == JdJob::Q;
    let mk = m * k;
    let nl = n * l;
    if tc.nrows() < mk || (mk > 0 && tc.ncols() < l) {
        return Err(Error::IllegalArgument("TC"));
    }
    if n > 1 && (tr.nrows() < k || tr.ncols() < (n - 1) * l) {
        return Err(Error::IllegalArgument("TR"));
    }
    if m.min(n).min(k).min(l) == 0 {
        return Ok(Mb02jx { rnk: 0, q: compq.then(|| Mat::zeros(mk, 0)), r: Mat::zeros(nl, 0), jpvt: vec![], tol1: 0.0, tol2: 0.0 });
    }
    let tcm = tc.subrows(0, mk).subcols(0, l);
    let mut rm = Mat::<f64>::zeros(nl, mk.min(nl) + 3 * l + 2 * k + 2);
    let r = Fl::new(&mut rm);
    let kd = |j: usize, b: MatRef<'_, f64>, c: MatMut<'_, f64>| -> Result<()> {
        // C := T(:, L+1:N*L)^T B, the Toeplitz matrix of block columns 2..N.
        mb02kd(Ldblk::Row, Trans::Yes, k, l, m, n - 1, 1.0, 0.0, tc.subrows(0, (m - 1) * k).subcols(0, l), tr.subrows(0, k).subcols(0, (n - 1) * l), b.subcols(0, j), c)
    };
    if mk <= l {
        let mut w = tcm.to_owned();
        let tau = dgeqrf(w.as_mut());
        upper_transposed(w.as_ref(), mk, r);
        let mut qq = w.as_ref().subcols(0, mk).to_owned();
        dorgqr(qq.as_mut(), Col::from_fn(mk, |i| tau[i]).as_ref());
        if n > 1 {
            kd(mk, qq.as_ref(), rm.as_mut().submatrix_mut(l, 0, (n - 1) * l, mk))?;
        }
        return Ok(Mb02jx {
            rnk: mk,
            q: compq.then_some(qq),
            r: rm.subcols(0, mk).to_owned(),
            jpvt: (0..mk).collect(),
            tol1: 0.0,
            tol2: 0.0,
        });
    }
    // Generalized Schur algorithm.
    let mut ltol1 = tol1;
    let mut ltol2 = tol2;
    let mut qm = Mat::<f64>::zeros(mk, mk.min(nl) + 3 * l + 2 * k + 2);
    let q = Fl::new(&mut qm);
    let mut jpvt = vec![0usize; mk.min(nl) + l + 1]; // 1-based entries, index 1..
    let mut qr = tcm.to_owned();
    let (p0, tau) = dgeqp3(qr.as_mut());
    for i in 0..l {
        jpvt[i + 1] = p0[i] + 1;
    }
    if ltol1 < 0.0 {
        let temp = 1.0 / (l as f64).sqrt();
        let mut x = Col::<f64>::from_fn(l, |_| temp);
        let mut nrm = 0.0;
        let rt = qr.as_ref().submatrix(0, 0, l, l);
        for _ in 0..5 {
            dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, rt, x.as_mut());
            dtrmv(Uplo::Upper, Trans::Yes, Diag::NonUnit, rt, x.as_mut());
            nrm = dnrm2(x.as_ref());
            let s = 1.0 / nrm;
            for v in x.iter_mut() {
                *v *= s;
            }
        }
        ltol1 = (nrm * EPS).sqrt();
    }
    let mut i = l;
    while i > 0 && qr[(i - 1, i - 1)].abs() <= ltol1 {
        i -= 1;
    }
    let mut rrnk = i;
    let mut rrdf = l - rrnk;
    upper_transposed(qr.as_ref(), rrnk, r);
    if rrnk > 1 {
        for j in 2..=rrnk {
            for ii in 1..=(j - 1).min(l - 1) {
                r.set(ii, j, 0.0);
            }
        }
    }
    dorgqr(qr.as_mut(), Col::from_fn(rrnk, |i| tau[i]).as_ref());
    if n > 1 {
        kd(rrnk, qr.as_ref(), rm.as_mut().submatrix_mut(l, 0, (n - 1) * l, rrnk))?;
    }
    if compq {
        qm.as_mut().submatrix_mut(0, 0, mk, l).copy_from(&qr);
    }
    if n == 1 {
        return Ok(Mb02jx {
            rnk: rrnk,
            q: compq.then(|| qm.subcols(0, rrnk).to_owned()),
            r: rm.subcols(0, rrnk).to_owned(),
            jpvt: (1..=mk.min(nl)).map(|j| jpvt[j] - 1).collect(),
            tol1: ltol1,
            tol2: 0.0,
        });
    }
    if ltol2 < 0.0 {
        ltol2 = (n * l) as f64 * EPS.sqrt();
    }
    for j in 1..=l {
        for c in 1..=rrnk {
            r.set(l + jpvt[j], rrnk + c, r.get(j, c));
        }
    }
    if n > 2 {
        for c in 1..=rrnk {
            for ii in 1..=(n - 2) * l {
                r.set(2 * l + ii, rrnk + c, r.get(l + ii, c));
            }
        }
    }
    let nm1l = (n - 1) * l;
    if rrdf > 0 {
        for j in 1..=rrdf.min(k) {
            for ii in 1..=nm1l {
                r.set(l + ii, 2 * rrnk + j, tr[(j - 1, ii - 1)]);
            }
        }
    }
    // DWORK(1..): [A2 part (K-RRDF cols) | R(L+1:NL, 1:RRNK) | transposed T blocks (K cols)], ld (N-1)*L.
    let kmr = k.saturating_sub(rrdf);
    // Exact leading dimension (N-1)*L: offsets below move across columns.
    let mut gv = vec![0.0f64; nm1l * (kmr + rrnk + k + 2 * l + 2)];
    let g = Fl { p: gv.as_mut_ptr(), ld: nm1l };
    for j in 1..=kmr {
        for ii in 1..=nm1l {
            g.set(ii, j, tr[(rrdf + j - 1, ii - 1)]);
        }
    }
    let mut pnr = nm1l * kmr + 1;
    for c in 1..=rrnk {
        for ii in 1..=nm1l {
            unsafe { *g.lin(pnr + (ii - 1) + (c - 1) * nm1l) = r.get(l + ii, c) };
        }
    }
    let mut pdw = pnr + nm1l * rrnk;
    let mut pt = (m - 1) * k + 1;
    for _ in 1..=m.min(n - 1) {
        for c in 0..k {
            for rr in 0..l {
                unsafe { *g.lin(pdw + rr + c * nm1l) = tc[(pt - 1 + c, rr)] };
            }
        }
        pt = pt.wrapping_sub(k);
        pdw += l;
    }
    let mut pt = 1;
    for _ in m + 1..n {
        for c in 0..k {
            for rr in 0..l {
                unsafe { *g.lin(pdw + rr + c * nm1l) = tr[(c, pt - 1 + rr)] };
            }
        }
        pt += l;
        pdw += l;
    }
    // Q workspace regions DWORK(PDQ), DWORK(PNQ), ld M*K.
    let mut wv = vec![0.0f64; mk * if compq { kmr + rrnk + k + 2 * l + 2 } else { 1 }];
    let w = Fl { p: wv.as_mut_ptr(), ld: mk };
    let mut pdq = 1usize;
    let mut pnq = pdq + mk * kmr;
    if compq {
        for c in 1..=rrnk {
            for ii in 1..=mk {
                unsafe { *w.lin(pnq + (ii - 1) + (c - 1) * mk) = q.get(ii, c) };
            }
        }
        if m > 1 {
            for c in 1..=rrnk {
                for ii in 1..=(m - 1) * k {
                    q.set(k + ii, rrnk + c, q.get(ii, c));
                }
            }
        }
        for c in 1..=rrnk {
            for ii in 1..=k {
                q.set(ii, rrnk + c, 0.0);
            }
        }
        for c in 1..=rrdf {
            for ii in 1..=mk {
                q.set(ii, 2 * rrnk + c, if ii == c { 1.0 } else { 0.0 });
            }
        }
        for c in 1..=kmr {
            for ii in 1..=mk {
                let v = if ii > rrdf && ii - rrdf == c { 1.0 } else { 0.0 };
                unsafe { *w.lin(pdq + (ii - 1) + (c - 1) * mk) = v };
            }
        }
        for c in 1..=k {
            for ii in 1..=mk {
                unsafe { *w.lin(pnq + mk * rrnk + (ii - 1) + (c - 1) * mk) = 0.0 };
            }
        }
    }
    let mut ppr = 1usize;
    let mut rnk = rrnk;
    let mut rdef = rrdf as isize;
    let (ki, li) = (k as isize, l as isize);
    let mut len = nl;
    let gap = nl - nl.min(mk);
    let mut kk = (li + ki - rdef).min(li).min(mk as isize - li);
    let top = mk.min(nl);
    let mut i = l + 1;
    while i <= top {
        let last = i + l > top;
        let kku = kk as usize;
        let pp = kku + (ki - rdef).max(0) as usize;
        let qn = (li + ki - rdef) as usize;
        len -= l;
        let cu = unsafe {
            mb02cu(
                Typeg::Deficient,
                0,
                r.view(r.ix(i, rnk + 1), kku, kku),
                g.view(g.lin(ppr), kku, pp - kku),
                g.view(g.lin(pnr), kku, qn),
                ltol1,
            )
        };
        let cu = match cu {
            Ok(c) => c,
            Err(Error::Computation { .. }) => {
                return Err(Error::Computation { info: 1, reason: "the negative generator dominates (Schur algorithm breakdown)" });
            }
            Err(e) => return Err(e),
        };
        rrnk = cu.rnk.unwrap_or(0);
        let mut inv = vec![0usize; kku];
        for j in i..i + kku {
            jpvt[j] = cu.ipvt[j - i] + i;
            inv[jpvt[j] - i] = j;
        }
        for j in i..i + kku {
            let mut jj = j;
            while inv[jj - i] != j {
                jj += 1;
            }
            if jj != j {
                inv[jj - i] = inv[j - i];
                for c in 1..=rnk {
                    let t = r.get(j, c);
                    r.set(j, c, r.get(jj, c));
                    r.set(jj, c, t);
                }
            }
        }
        for j in i + kku..i + l {
            jpvt[j] = j;
        }
        if len > kku {
            unsafe {
                mb02cv(
                    TypeG::Deficient,
                    Struct::None,
                    0,
                    rrnk,
                    r.view_ref(r.ix(i, rnk + 1), kku, kku),
                    g.view_ref(g.lin(ppr), kku, pp - kku),
                    g.view_ref(g.lin(pnr), kku, qn),
                    r.view(r.ix(i + kku, rnk + 1), len - kku, kku),
                    g.view(g.lin(ppr + kku), len - kku, pp - kku),
                    g.view(g.lin(pnr + kku), len - kku, qn),
                    &cu.cs,
                )?;
            }
        }
        if compq {
            unsafe {
                mb02cv(
                    TypeG::Deficient,
                    Struct::None,
                    0,
                    rrnk,
                    r.view_ref(r.ix(i, rnk + 1), kku, kku),
                    g.view_ref(g.lin(ppr), kku, pp - kku),
                    g.view_ref(g.lin(pnr), kku, qn),
                    q.view(q.ix(1, rnk + 1), mk, kku),
                    w.view(w.lin(pdq), mk, pp - kku),
                    w.view(w.lin(pnq), mk, qn),
                    &cu.cs,
                )?;
            }
        }
        let mut nzc = 0usize;
        for j in (rrnk + 1..=kku).rev() {
            if r.get(i + j - 1, rnk + j).abs() <= ltol1 {
                nzc += 1;
            }
        }
        let mut pt = pnr;
        for j in rrnk + 1..=kku.saturating_sub(nzc) {
            let temp = r.get(i + j - 1, rnk + j);
            let cnt = len as isize - j as isize - gap as isize;
            if cnt > 0 {
                let cnt = cnt as usize;
                let a = g.getl(pt + j - 1);
                for t in 0..cnt {
                    let v = r.get(i + j + t, rnk + j) * temp - a * g.getl(pt + j + t);
                    r.set(i + j + t, rnk + j, v);
                }
                let nrm = dnrm2(Col::from_fn(cnt, |t| r.get(i + j + t, rnk + j)).as_ref());
                if nrm > ltol2 * temp.abs() {
                    return Err(Error::Computation { info: 2, reason: "inconsistent offdiagonal elements (Schur algorithm breakdown)" });
                }
            }
            pt += nm1l;
        }
        rrdf = kku - rrnk;
        for c in rnk + 1..=rnk + rrnk {
            for ii in 1..i {
                r.set(ii, c, 0.0);
            }
        }
        for b in 1..rrnk {
            for a in 1..=b.min(l - 1) {
                r.set(i + a - 1, rnk + 1 + b, 0.0);
            }
        }
        if !last {
            kk = (li + ki - rdef - rrdf as isize + nzc as isize).min(li).min(mk as isize - i as isize - li + 1);
            if kk <= 0 {
                rnk += rrnk;
                break;
            }
            let kkn = kk;
            for c in rnk + rrnk + 1..=rnk + rrnk + rrdf {
                for ii in i..i + l {
                    r.set(ii, c, 0.0);
                }
            }
            if rrdf > nzc && nzc > 0 {
                let cpcol = (nzc as isize).min(kkn) as usize;
                for j in rnk + rrnk + 1..=rnk + rrnk + cpcol {
                    for t in 0..len - l {
                        r.set(i + l + t, j, r.get(i + l + t, j + rrdf - nzc));
                    }
                }
            }
            let cpcol = (rrnk as isize).min(kkn - nzc as isize);
            if cpcol > 0 {
                let cpcol = cpcol as usize;
                for j in i..i + l {
                    for c in 0..cpcol {
                        r.set(jpvt[j] + l, rnk + rrnk + nzc + 1 + c, r.get(j, rnk + 1 + c));
                    }
                }
                if len > 2 * l {
                    for c in 0..cpcol {
                        for t in 0..len - 2 * l {
                            r.set(i + 2 * l + t, rnk + rrnk + nzc + 1 + c, r.get(i + l + t, rnk + 1 + c));
                        }
                    }
                }
            }
            ppr += l;
            let cpcol = (ki - rdef).min(kkn - rrnk as isize - nzc as isize);
            if cpcol > 0 {
                let cpcol = cpcol as usize;
                for c in 0..cpcol {
                    for t in 0..len - l {
                        r.set(i + l + t, rnk + 2 * rrnk + nzc + 1 + c, g.getl(ppr + t + c * nm1l));
                    }
                }
                ppr += cpcol * nm1l;
            }
            pnr = (pnr as isize + (rrdf as isize - nzc as isize) * nm1l as isize + li) as usize;
            if compq {
                if rrdf > nzc && nzc > 0 {
                    let cpcol = (nzc as isize).min(kkn) as usize;
                    for j in rnk + rrnk + 1..=rnk + rrnk + cpcol {
                        for t in 1..=mk {
                            q.set(t, j, q.get(t, j + rrdf - nzc));
                        }
                    }
                }
                let cpcol = (rrnk as isize).min(kkn - nzc as isize);
                if cpcol > 0 {
                    let cpcol = cpcol as usize;
                    for c in 0..cpcol {
                        for t in 1..=k {
                            q.set(t, rnk + rrnk + nzc + 1 + c, 0.0);
                        }
                        if m > 1 {
                            for t in 1..=(m - 1) * k {
                                q.set(k + t, rnk + rrnk + nzc + 1 + c, q.get(t, rnk + 1 + c));
                            }
                        }
                    }
                }
                let cpcol = (ki - rdef).min(kkn - rrnk as isize - nzc as isize);
                if cpcol > 0 {
                    let cpcol = cpcol as usize;
                    for c in 0..cpcol {
                        for t in 1..=mk {
                            q.set(t, rnk + 2 * rrnk + nzc + 1 + c, w.getl(pdq + (t - 1) + c * mk));
                        }
                    }
                    pdq += cpcol * mk;
                }
                pnq = (pnq as isize + (rrdf as isize - nzc as isize) * mk as isize) as usize;
            }
        }
        rnk += rrnk;
        rdef += rrdf as isize - nzc as isize;
        i += l;
    }
    Ok(Mb02jx {
        rnk,
        q: compq.then(|| qm.subcols(0, rnk).to_owned()),
        r: rm.subcols(0, rnk).to_owned(),
        jpvt: (1..=top).map(|j| jpvt[j] - 1).collect(),
        tol1: ltol1,
        tol2: ltol2,
    })
}
