//! AB13MD: upper bound on the structured singular value (SSS-AB13MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{c64, Mat, MatRef};
use std::borrow::Cow;

/// Column `j` of `a` as a contiguous slice (copied when strided).
fn col_cow<'a>(a: MatRef<'a, c64>, j: usize) -> Cow<'a, [c64]> {
    match a.col(j).try_as_col_major() {
        Some(c) => Cow::Borrowed(c.as_slice()),
        None => Cow::Owned(a.col(j).iter().copied().collect()),
    }
}

/// `y += x * alpha`, elementwise over contiguous complex slices.
fn caxpy(alpha: c64, x: &[c64], y: &mut [c64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += *xi * alpha;
    }
}

/// Whether `x` carries information from a previous call (Fortran FACT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab13mdFact {
    /// FACT = 'F': `x` holds the output of a previous call.
    Previous,
    /// FACT = 'N': no previous information; Osborne scaling is used.
    NoInfo,
}

/// Type of an uncertainty block (Fortran ITYPE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockType {
    /// ITYPE = 1: real scalar block (size must be 1).
    Real,
    /// ITYPE = 2: complex full block.
    Complex,
}

/// Result of [`ab13md`].
#[derive(Debug, Clone)]
pub struct Ab13mdResult {
    /// Upper bound on the structured singular value.
    pub bound: f64,
    /// Diagonal of D.
    pub d: Vec<f64>,
    /// Diagonal of G; `Z'*D^2*Z + i*(G*Z-Z'*G) - BOUND^2*D^2` is negative semidefinite.
    pub g: Vec<f64>,
}

const ALPHA: f64 = 100.0;
const BETA: f64 = 1.0e-2;
const THETA: f64 = 1.0e-2;
const C1: f64 = 1.0e-3;
const C2: f64 = 1.0e-2;
const C3: f64 = 0.25;
const C4: f64 = 0.9;
const C5: f64 = 1.5;
const C6: f64 = 1.0e1;
const C7: f64 = 1.0e2;
const C8: f64 = 1.0e3;
const C9: f64 = 1.0e4;

fn err6() -> Error {
    Error::Computation { info: 6, reason: "error computing eigenvalues or singular values" }
}
fn err5() -> Error {
    Error::Computation { info: 5, reason: "error solving linear equations or inverting a matrix" }
}

fn smax(a: MatRef<'_, c64>) -> Result<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Ok(0.0);
    }
    let s = a.singular_values().map_err(|_| err6())?;
    Ok(s[0])
}

fn eig(a: &Mat<c64>) -> Result<Vec<c64>> {
    a.eigenvalues().map_err(|_| err6())
}

fn fro(v: &[f64]) -> f64 {
    v.iter().map(|t| t * t).sum::<f64>().sqrt()
}

/// Fixed data of the LMI problem: A(x) = A0 + AA*x, diag B(x) = B0d + BBd*xD.
struct Lmi {
    n: usize,
    m: usize,
    mt: usize,
    a0: Vec<c64>,
    aa: Vec<c64>,
    b0d: Vec<f64>,
    bbd: Vec<f64>,
}

impl Lmi {
    fn a(&self, x: &[f64]) -> Vec<c64> {
        let nn = self.n * self.n;
        let mut r = self.a0.clone();
        for (j, &xj) in x.iter().enumerate().take(self.mt) {
            for i in 0..nn {
                r[i] += self.aa[i + j * nn] * xj;
            }
        }
        r
    }
    fn b(&self, xd: &[f64]) -> Vec<f64> {
        let mut r = self.b0d.clone();
        for j in 0..self.m - 1 {
            for i in 0..self.n {
                r[i] += self.bbd[i + j * self.n] * xd[j];
            }
        }
        r
    }
    /// lambda*diag(b) - A.
    fn shifted(&self, lam: f64, b: &[f64], a: &[c64]) -> Mat<c64> {
        let n = self.n;
        Mat::from_fn(n, n, |i, j| {
            let v = -a[i + j * n];
            if i == j { v + c64::new(lam * b[i], 0.0) } else { v }
        })
    }
    /// Barrier terms xD-beta, alpha-xD, xG+tau, tau-xG.
    fn barrier(&self, x: &[f64], tau: f64) -> Vec<f64> {
        let m1 = self.m - 1;
        let xd = &x[..m1];
        let xg = &x[m1..self.mt];
        let mut v: Vec<f64> = xd.iter().map(|t| t - BETA).collect();
        v.extend(xd.iter().map(|t| ALPHA - t));
        v.extend(xg.iter().map(|t| t + tau));
        v.extend(xg.iter().map(|t| tau - t));
        v
    }
    /// Feasibility of y = (lambda, x): eig(lambda*B - A) > 0 and barrier > 0.
    fn pos(&self, y: &[f64], tau: f64) -> Result<(bool, Vec<f64>)> {
        let x = &y[1..];
        let b = self.b(&x[..self.m - 1]);
        let a = self.a(x);
        let ev = eig(&self.shifted(y[0], &b, &a))?;
        let emin = ev.iter().map(|e| e.re).fold(f64::INFINITY, f64::min);
        let temp = self.barrier(x, tau).into_iter().fold(f64::INFINITY, f64::min);
        Ok((!(temp <= 0.0 || emin <= 0.0), b))
    }
}

fn inverse_c(f: &Mat<c64>) -> Result<Mat<c64>> {
    let lu = f.partial_piv_lu();
    if lu.U().diagonal().column_vector().iter().any(|u| u.re == 0.0 && u.im == 0.0) {
        return Err(err5());
    }
    Ok(lu.inverse())
}

fn solve_r(h: &Mat<f64>, rhs: &[f64]) -> Result<Vec<f64>> {
    let k = rhs.len();
    let lu = h.partial_piv_lu();
    if lu.U().diagonal().column_vector().iter().any(|&u| u == 0.0) {
        return Err(err5());
    }
    let mut c = Mat::from_fn(k, 1, |i, _| rhs[i]);
    lu.solve_in_place(c.as_mut());
    Ok((0..k).map(|i| c[(i, 0)]).collect())
}

/// AB13MD: upper bound `bound` on the structured singular value of the
/// complex `n x n` matrix `z` for the uncertainty structure given by the
/// block sizes `nblock` and types `itype` (real blocks have size 1).
///
/// `x` has length at least `m + mr - 1` (`mr` = number of real blocks). With
/// [`Ab13mdFact::Previous`] and `nblock[0] < n` it must hold the output of a
/// previous call; on exit (when `nblock[0] < n`) it holds data for a next call
/// on a nearby matrix. When `nblock[0] == n`, `x` is not referenced.
///
/// Errors: INFO = 1 nonpositive block size, 2 block sizes do not sum to `n`,
/// 3 real block of size > 1, 5 linear solve or inversion failed, 6
/// eigenvalue or singular value computation failed.
///
/// Purpose: Port of SLICOT AB13MD (Fan-Tits-Doyle mu upper bound).
/// Rationale: The Fortran iteration is ported step by step; LAPACK eigen/SVD/LU calls map to faer.
/// Reference: Req: SSS-AB13MD, plans/20261218_173616_complete-slicot-port.md
pub fn ab13md(
    fact: Ab13mdFact,
    z: MatRef<'_, c64>,
    nblock: &[usize],
    itype: &[BlockType],
    x: &mut [f64],
) -> Result<Ab13mdResult> {
    let xfact = fact == Ab13mdFact::Previous;
    let n = z.nrows();
    if z.ncols() != n {
        return Err(Error::IllegalArgument("Z"));
    }
    let m = nblock.len();
    if m < 1 {
        return Err(Error::IllegalArgument("M"));
    }
    if itype.len() != m {
        return Err(Error::IllegalArgument("ITYPE"));
    }
    let mut nsum = 0;
    let mut mr = 0;
    for i in 0..m {
        if nblock[i] < 1 {
            return Err(Error::Computation { info: 1, reason: "block sizes must be positive" });
        }
        if itype[i] == BlockType::Real && nblock[i] > 1 {
            return Err(Error::Computation { info: 3, reason: "real block size must be 1" });
        }
        nsum += nblock[i];
        if itype[i] == BlockType::Real {
            mr += 1;
        }
    }
    if nsum != n {
        return Err(Error::Computation { info: 2, reason: "sum of block sizes must equal N" });
    }
    let mt = m + mr - 1;
    let mut d = vec![1.0; n];
    let mut g = vec![0.0; n];
    let zf = z.norm_l2();
    if zf == 0.0 {
        return Ok(Ab13mdResult { bound: 0.0, d, g });
    }
    if nblock[0] == n {
        let bound = if itype[0] == BlockType::Real { 0.0 } else { smax(z)? };
        return Ok(Ab13mdResult { bound, d, g });
    }
    if x.len() < mt {
        return Err(Error::IllegalArgument("X"));
    }

    let eps = f64::EPSILON;
    let tol = C7 * eps.sqrt();
    let tol2 = C9 * eps;
    let tol3 = C6 * eps;
    let tol4 = C1;
    let tol5 = C1;
    let regpar = C8 * eps;

    let mut cum = vec![0usize; m + 1];
    for i in 1..=m {
        cum[i] = cum[i - 1] + nblock[i - 1];
    }
    let blk = |i: usize, j: usize| z.submatrix(cum[i], cum[j], nblock[i], nblock[j]);

    // Scaling factors (DWORK(IW2+1:IW2+M)).
    let mut dsc = vec![1.0; m];
    if !xfact {
        // Osborne scaling.
        let mut w = vec![0.0; m * m];
        for j in 0..m {
            for i in 0..m {
                if i != j {
                    w[i + j * m] = smax(blk(i, j))? + zf * tol2;
                }
            }
        }
        let mut rats = vec![0.0; m];
        loop {
            let hn = fro(&rats.iter().map(|r| r - 1.0).collect::<Vec<_>>());
            if hn <= tol2 {
                break;
            }
            for k in 0..m {
                let colsum: f64 = (0..m).map(|i| w[i + k * m]).sum();
                let rowsum: f64 = (0..m).map(|j| w[k + j * m]).sum();
                let rat = (colsum / rowsum).sqrt();
                rats[k] = rat;
                for i in 0..m {
                    w[i + k * m] /= rat;
                }
                for j in 0..m {
                    w[k + j * m] *= rat;
                }
                dsc[k] *= rat;
            }
        }
        let s = dsc[0];
        for v in dsc.iter_mut() {
            *v /= s;
        }
    } else {
        for i in 1..m {
            dsc[i] = x[i - 1].sqrt();
        }
    }
    let mut zw = z.to_owned();
    for j in 0..m {
        for i in 0..m {
            if i != j {
                let f = dsc[i] / dsc[j];
                for c in cum[j]..cum[j + 1] {
                    for r in cum[i]..cum[i + 1] {
                        zw[(r, c)] *= f;
                    }
                }
            }
        }
    }
    let znorm = smax(zw.as_ref())?;
    for c in 0..n {
        for r in 0..n {
            zw[(r, c)] *= 1.0 / znorm;
        }
    }

    // Build A0, AA, B0d, BBd, BB.
    let nn = n * n;
    let pind = |k: usize| -> Vec<f64> { (0..n).map(|i| if i >= cum[k] && i < cum[k + 1] { 1.0 } else { 0.0 }).collect() };
    let zpz = |p: &[f64]| -> Vec<c64> {
        // Z'*P*Z, column-major.
        let mut r = vec![c64::new(0.0, 0.0); nn];
        // Reference: plans/20261219_184953_simd-vectorization.md
        let cols: Vec<Cow<[c64]>> = (0..n).map(|c| col_cow(zw.as_ref(), c)).collect();
        for j in 0..n {
            for i in 0..n {
                let mut s = c64::new(0.0, 0.0);
                for ((zi, zj), pl) in cols[i].iter().zip(cols[j].iter()).zip(p) {
                    s += zi.conj() * zj * pl;
                }
                r[i + j * n] = s;
            }
        }
        r
    };
    let p0 = pind(0);
    let a0 = zpz(&p0);
    let b0d = p0;
    let mut aa = vec![c64::new(0.0, 0.0); nn * mt];
    let mut bbd = vec![0.0; n * (m - 1)];
    let mut bb = vec![0.0; nn * mt];
    for k in 1..m {
        let p = pind(k);
        let t = zpz(&p);
        aa[(k - 1) * nn..k * nn].copy_from_slice(&t);
        bbd[(k - 1) * n..k * n].copy_from_slice(&p);
        for i in 0..n {
            bb[i + i * n + (k - 1) * nn] = p[i];
        }
    }
    let ci = c64::new(0.0, 1.0);
    let mut l = 0;
    for k in 0..m {
        if itype[k] == BlockType::Real {
            l += 1;
            let p = pind(k);
            let pz = |i: usize, j: usize| zw[(i, j)] * p[i];
            let off = (m - 2 + l) * nn;
            for j in 0..n {
                for i in 0..=j {
                    let tij = pz(i, j);
                    let tji = pz(j, i);
                    aa[off + i + j * n] = ci * (tij - tji.conj());
                    aa[off + j + i * n] = ci * (tji - tij.conj());
                }
            }
        }
    }
    let lmi = Lmi { n, m, mt, a0, aa, b0d, bbd };

    // Initial x.
    for v in x.iter_mut().take(m - 1) {
        *v = 1.0;
    }
    if mr > 0 {
        if !xfact {
            for v in x[m - 1..mt].iter_mut() {
                *v = 0.0;
            }
        } else {
            let mut l = 0;
            for k in 0..m {
                if itype[k] == BlockType::Real {
                    l += 1;
                    x[m - 2 + l] /= dsc[k] * dsc[k];
                }
            }
        }
    }

    let mut svlam = 1.0 / eps;
    let mut c = 1.0;
    let mut h = Mat::<f64>::identity(mt, mt);
    let mut iter: i64 = -1;
    let mut y = vec![0.0; mt + 1];
    let mut yf = vec![0.0; mt + 1];
    let mut yw;
    let mut tau = 0.0;

    loop {
        // Label 390.
        iter += 1;
        let a = lmi.a(&x[..mt]);
        let bv = lmi.b(&x[..m - 1]);
        let ba = Mat::from_fn(n, n, |i, j| a[i + j * n] * (1.0 / bv[i]));
        let e = eig(&ba)?.iter().map(|v| v.re).fold(f64::NEG_INFINITY, f64::max);
        if mr > 0 {
            let snorm = x[m - 1..mt].iter().map(|t| t.abs()).fold(0.0, f64::max);
            tau = if snorm > 40.0 {
                C7
            } else if snorm > 8.0 {
                50.0
            } else if snorm > 4.0 {
                10.0
            } else if snorm > 1.0 {
                5.0
            } else {
                2.0
            };
        }
        let dlambd;
        if iter == 0 {
            dlambd = e + C1;
        } else {
            y[0] = e;
            y[1..].copy_from_slice(&x[..mt]);
            dlambd = (1.0 - THETA) * y[0] + THETA * yf[0];
            let y18 = y[1..].to_vec();
            let y19 = yf[1..].to_vec();
            let mut l = 0;
            loop {
                let t = THETA / 2f64.powi(l);
                for i in 0..mt {
                    x[i] = (1.0 - t) * y18[i] + t * y19[i];
                }
                let at = lmi.a(&x[..mt]);
                let bt = lmi.b(&x[..m - 1]);
                let s = THETA * BETA * (yf[0] - y[0]) / 2.0;
                let w = Mat::from_fn(n, n, |i, j| {
                    let v = at[i + j * n];
                    if i == j { v + c64::new(s - dlambd * bt[i], 0.0) } else { v }
                });
                let emax = eig(&w)?.iter().map(|v| v.re).fold(f64::NEG_INFINITY, f64::max);
                if emax <= 0.0 {
                    break;
                }
                l += 1;
            }
        }
        // Label 515.
        y[0] = dlambd;
        y[1..].copy_from_slice(&x[..mt]);
        if svlam - dlambd < tol {
            let bound = e.max(0.0).sqrt() * znorm;
            for i in 0..m - 1 {
                x[i] *= dsc[i + 1] * dsc[i + 1];
            }
            let sq: Vec<f64> = x[..m - 1].iter().map(|t| t.sqrt()).collect();
            d = lmi.b(&sq);
            let mut j = 0;
            let mut l = 0;
            for k in 0..m {
                j += nblock[k];
                if itype[k] == BlockType::Real {
                    l += 1;
                    x[m - 2 + l] *= dsc[k] * dsc[k];
                    g[j - 1] = x[m - 2 + l];
                }
            }
            for v in g.iter_mut() {
                *v *= znorm;
            }
            return Ok(Ab13mdResult { bound, d, g });
        }
        svlam = dlambd;

        // Barrier value and gradient at x for the current lambda.
        let grad = |xx: &[f64], tau: f64| -> Result<(f64, Vec<f64>, Vec<f64>, Mat<c64>, Vec<c64>)> {
            let a = lmi.a(xx);
            let b = lmi.b(&xx[..m - 1]);
            let f = lmi.shifted(dlambd, &b, &a);
            let mut detf = c64::new(1.0, 0.0);
            for v in eig(&f)? {
                detf *= v;
            }
            let finv = inverse_c(&f)?;
            let bar = lmi.barrier(xx, tau);
            let prod: f64 = bar.iter().product();
            let temp = detf.re.max(eps);
            let phi = -temp.ln() - prod.ln();
            // gfull = dlambd*BB - AA.
            let mut gf = vec![c64::new(0.0, 0.0); nn * mt];
            for i in 0..nn * mt {
                gf[i] = c64::new(dlambd * bb[i], 0.0) - lmi.aa[i];
            }
            let m1 = m - 1;
            let mut gr = vec![0.0; mt];
            for j in 0..mt {
                let mut s = c64::new(0.0, 0.0);
                for p in 0..nn {
                    s += gf[p + j * nn].conj() * finv[(p % n, p / n)];
                }
                let bt = if j < m1 {
                    1.0 / (xx[j] - BETA) - 1.0 / (ALPHA - xx[j])
                } else {
                    1.0 / (xx[j] + tau) - 1.0 / (tau - xx[j])
                };
                gr[j] = -s.re - bt;
            }
            Ok((phi, gr, b, finv, gf))
        };

        // DO 800: damped steps with the previous Hessian.
        for _k in 0..m {
            let (phi, gr, _, _, _) = grad(&x[..mt], tau)?;
            let hv = solve_r(&h, &gr)?;
            let mut stsize: f64 = 1.0;
            let xd = &x[..m - 1];
            let xg = &x[m - 1..mt];
            let mut mins = |vals: &mut dyn Iterator<Item = f64>| {
                if let Some(t) = vals.fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.min(v)))) {
                    stsize = stsize.min(t);
                }
            };
            mins(&mut (0..m - 1).filter(|&i| hv[i] > 0.0).map(|i| (xd[i] - BETA) / hv[i]));
            mins(&mut (0..m - 1).filter(|&i| hv[i] < 0.0).map(|i| (ALPHA - xd[i]) / (-hv[i])));
            if mr > 0 {
                let hg = &hv[m - 1..];
                mins(&mut (0..mr).filter(|&i| hg[i] > 0.0).map(|i| (xg[i] + tau) / hg[i]));
                mins(&mut (0..mr).filter(|&i| hg[i] < 0.0).map(|i| (tau - xg[i]) / (-hg[i])));
            }
            stsize *= C4;
            if stsize >= tol4 {
                let xn: Vec<f64> = (0..mt).map(|i| x[i] - stsize * hv[i]).collect();
                let a = lmi.a(&xn);
                let b = lmi.b(&xn[..m - 1]);
                let ev = eig(&lmi.shifted(dlambd, &b, &a))?;
                let emin = ev.iter().map(|v| v.re).fold(f64::INFINITY, f64::min);
                let mut prod: f64 = ev.iter().map(|v| v.re).product();
                prod *= lmi.barrier(&xn, tau).iter().product::<f64>();
                if emin <= 0.0 || -prod.ln() >= phi {
                    stsize /= 10.0;
                } else {
                    x[..mt].copy_from_slice(&xn);
                }
            }
            if stsize < tol4 {
                break;
            }
        }

        // Label 810: Newton iterations to the analytic center.
        let (bfin, finv, gf20) = loop {
            let (phi, gr, _b, finv, gf) = grad(&x[..mt], tau)?;
            // IZ20 = Finv * G_k for each k.
            let mut g20 = vec![c64::new(0.0, 0.0); nn * mt];
            // Reference: plans/20261219_184953_simd-vectorization.md
            // Column axpys keep each entry's sum over p in order.
            let fcols: Vec<Cow<[c64]>> = (0..n).map(|p| col_cow(finv.as_ref(), p)).collect();
            for k in 0..mt {
                for j in 0..n {
                    let out = &mut g20[k * nn + j * n..k * nn + (j + 1) * n];
                    for (p, fc) in fcols.iter().enumerate() {
                        caxpy(gf[k * nn + p + j * n], fc, out);
                    }
                }
            }
            h = Mat::zeros(mt, mt);
            for k in 0..mt {
                // IZ23 = (G20_k)^H.
                let z23: Vec<c64> = (0..nn).map(|p| g20[k * nn + (p / n) + (p % n) * n].conj()).collect();
                for j in 0..=k {
                    let mut s = c64::new(0.0, 0.0);
                    for p in 0..nn {
                        s += g20[j * nn + p].conj() * z23[p];
                    }
                    h[(k, j)] = s.re;
                }
            }
            for i in 0..mt {
                let xi = x[i];
                h[(i, i)] += if i < m - 1 {
                    1.0 / (xi - BETA).powi(2) + 1.0 / (ALPHA - xi).powi(2)
                } else {
                    1.0 / (xi + tau).powi(2) + 1.0 / (tau - xi).powi(2)
                };
            }
            for j in 0..mt {
                for i in 0..j {
                    let s = h[(i, j)] + h[(j, i)];
                    h[(i, j)] = s;
                    h[(j, i)] = s;
                }
            }
            // Label 1110: regularize until well conditioned.
            loop {
                let hnorm = h.norm_l2();
                let hnorm1 = (0..mt).map(|j| (0..mt).map(|i| h[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
                let lu = h.partial_piv_lu();
                if lu.U().diagonal().column_vector().iter().any(|&u| u == 0.0) {
                    return Err(err5());
                }
                let hi = lu.inverse();
                let ainv = (0..mt).map(|j| (0..mt).map(|i| hi[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
                let rcond = if hnorm1 == 0.0 || !ainv.is_finite() { 0.0 } else { 1.0 / (hnorm1 * ainv) };
                if rcond < tol3 {
                    for i in 0..mt {
                        h[(i, i)] += hnorm * regpar;
                    }
                } else {
                    break;
                }
            }
            let hv = solve_r(&h, &gr)?;
            let xn: Vec<f64> = (0..mt).map(|i| x[i] - hv[i]).collect();
            let a = lmi.a(&xn);
            let bn = lmi.b(&xn[..m - 1]);
            let ev = eig(&lmi.shifted(dlambd, &bn, &a))?;
            let mut vals: Vec<f64> = ev.iter().map(|v| v.re).collect();
            vals.extend(lmi.barrier(&xn, tau));
            let emin = vals.iter().cloned().fold(f64::INFINITY, f64::min);
            let pp: f64 = gr.iter().zip(&hv).map(|(a, b)| a * b).sum();
            let mut gtest = false;
            if emin > 0.0 {
                let prod: f64 = vals.iter().product();
                let t1 = -prod.ln();
                let t2 = phi - C2 * pp;
                let t3 = phi - C4 * pp;
                gtest = t1 >= t3 && t1 < t2;
            }
            let delta = pp.sqrt();
            if gtest || delta <= C3 {
                for i in 0..mt {
                    x[i] -= hv[i];
                }
            } else {
                for i in 0..mt {
                    x[i] -= hv[i] / (1.0 + delta);
                }
            }
            if delta < tol5 {
                break (bn, finv, g20);
            }
        };

        // Label 1260.
        yf[0] = dlambd;
        yf[1..].copy_from_slice(&x[..mt]);
        yw = yf.clone();
        let z21: Vec<c64> = (0..nn).map(|p| finv[(p / n, p % n)].conj() * bfin[p % n]).collect();
        let fb: Vec<f64> = (0..mt)
            .map(|j| {
                let mut s = c64::new(0.0, 0.0);
                for p in 0..nn {
                    s += gf20[j * nn + p].conj() * z21[p];
                }
                s.re
            })
            .collect();
        let h1 = solve_r(&h, &fb)?;
        let hn = fro(&h1);
        y[0] = dlambd - c / hn;
        for i in 0..mt {
            y[1 + i] = x[i] + c * h1[i] / hn;
        }
        let (mut pos, _) = lmi.pos(&y, tau)?;
        while pos {
            let y2 = y.clone();
            for i in 0..=mt {
                y[i] += C5 * (y[i] - yw[i]);
            }
            yw = y2;
            pos = lmi.pos(&y, tau)?.0;
        }
        loop {
            let y1: Vec<f64> = (0..=mt).map(|i| (y[i] + yw[i]) / 2.0).collect();
            if lmi.pos(&y1, tau)?.0 {
                yw = y1;
            } else {
                y = y1;
            }
            let yn1 = fro(&(0..=mt).map(|i| y[i] - yw[i]).collect::<Vec<_>>());
            let yn2 = fro(&(0..=mt).map(|i| y[i] - yf[i]).collect::<Vec<_>>());
            if yn1 < yn2 * THETA {
                break;
            }
        }
        c = fro(&(0..=mt).map(|i| yw[i] - yf[i]).collect::<Vec<_>>());
        x[..mt].copy_from_slice(&yw[1..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cm(n: usize, f: impl Fn(usize, usize) -> (f64, f64)) -> Mat<c64> {
        Mat::from_fn(n, n, |i, j| {
            let (a, b) = f(i, j);
            c64::new(a, b)
        })
    }

    #[test]
    fn full_complex_block_is_norm() {
        let z = cm(2, |i, j| ((i + 2 * j) as f64, (i as f64) - (j as f64)));
        let r = ab13md(Ab13mdFact::NoInfo, z.as_ref(), &[2], &[BlockType::Complex], &mut []).unwrap();
        let s = z.singular_values().unwrap()[0];
        assert!((r.bound - s).abs() < 1e-12);
    }

    #[test]
    fn zero_matrix_and_errors() {
        let z = Mat::<c64>::zeros(2, 2);
        let mut x = [0.0; 3];
        let r = ab13md(Ab13mdFact::NoInfo, z.as_ref(), &[1, 1], &[BlockType::Complex; 2], &mut x).unwrap();
        assert_eq!(r.bound, 0.0);
        let e = ab13md(Ab13mdFact::NoInfo, z.as_ref(), &[1, 2], &[BlockType::Complex; 2], &mut x);
        assert!(matches!(e, Err(Error::Computation { info: 2, .. })));
        let e = ab13md(Ab13mdFact::NoInfo, z.as_ref(), &[2, 0], &[BlockType::Complex; 2], &mut x);
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
        let z3 = Mat::<c64>::zeros(3, 3);
        let e = ab13md(Ab13mdFact::NoInfo, z3.as_ref(), &[2, 1], &[BlockType::Real, BlockType::Complex], &mut x);
        assert!(matches!(e, Err(Error::Computation { info: 3, .. })));
    }

    #[test]
    fn diagonal_complex_blocks_bound_is_spectral_radius_bound() {
        // For a diagonal matrix with scalar complex blocks, mu = max |z_ii|.
        let z = cm(3, |i, j| if i == j { (1.0 + i as f64, 0.5) } else { (0.0, 0.0) });
        let mut x = [0.0; 2];
        let r = ab13md(Ab13mdFact::NoInfo, z.as_ref(), &[1, 1, 1], &[BlockType::Complex; 3], &mut x).unwrap();
        let mu = (9.0f64 + 0.25).sqrt();
        assert!(r.bound >= mu * (1.0 - 1e-3) && r.bound <= mu * 1.01, "{}", r.bound);
    }
}
