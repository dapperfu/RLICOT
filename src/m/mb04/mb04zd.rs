//! MB04ZD: square-reduced Hamiltonian form by symplectic similarity (SSS-MB04ZD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dlartg::dlartg;
use crate::la::dsymv::dsymv;
use crate::la::dsyr2::dsyr2;
use crate::la::level2::dgemv;
use crate::types::{Side, Trans, Uplo};
use faer::{Col, MatMut};

/// Handling of the symplectic transformation `U = [U1 U2; -U2 U1]` (Fortran COMPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compu {
    /// 'N': not computed; `u` is not referenced.
    None,
    /// 'F' / 'I': `u = [U1 U2]` is formed.
    Form,
    /// 'V' / 'A': `[U1 U2]` given on entry is post-multiplied by the transformation.
    Accumulate,
}

fn col(v: impl Iterator<Item = f64>) -> Col<f64> {
    let v: Vec<f64> = v.collect();
    Col::from_fn(v.len(), |i| v[i])
}

fn rot_pair(a: &mut f64, b: &mut f64, c: f64, s: f64) {
    let t = c * *a + s * *b;
    *b = c * *b - s * *a;
    *a = t;
}

/// Apply reflector `v` (with `tau`) as a symplectic similarity to the
/// Hamiltonian `[A G; Q -A^T]` at step `j` (1-based), as in MB04ZD.
fn reflect(j: usize, v: &Col<f64>, tau: f64, a: &mut MatMut<'_, f64>, qg: &mut MatMut<'_, f64>) {
    let n = a.nrows();
    let nj = n - j;
    dlarf(Side::Left, v.as_ref(), tau, a.as_mut().submatrix_mut(j, 0, nj, n));
    dlarf(Side::Right, v.as_ref(), tau, a.as_mut().submatrix_mut(0, j, n, nj));
    dlarf(Side::Left, v.as_ref(), tau, qg.as_mut().submatrix_mut(j, 0, nj, j));
    for (uplo, c0) in [(Uplo::Lower, j), (Uplo::Upper, j + 1)] {
        if uplo == Uplo::Upper {
            dlarf(Side::Right, v.as_ref(), tau, qg.as_mut().submatrix_mut(0, j + 1, j, nj));
        }
        let mut w = Col::<f64>::zeros(nj);
        dsymv(uplo, tau, qg.as_ref().submatrix(j, c0, nj, nj), v.as_ref(), 0.0, w.as_mut());
        let t = -tau * (0..nj).map(|i| w[i] * v[i]).sum::<f64>() / 2.0;
        for i in 0..nj {
            w[i] += t * v[i];
        }
        dsyr2(uplo, -1.0, v.as_ref(), w.as_ref(), qg.as_mut().submatrix_mut(j, c0, nj, nj));
    }
}

/// Purpose: transform the Hamiltonian `H = [A G; Q -A^T]` to square-reduced
/// form (`H^2` block upper triangular with upper Hessenberg diagonal blocks)
/// by an orthogonal symplectic similarity, Van Loan's method.
/// Rationale: faithful port of the reflector/rotation sequence, which fixes the output form.
/// Assumptions: `a` is `n x n`; `qg` is `n x (n+1)` holding the lower triangle
/// of `Q` in columns `0..n` and the upper triangle of `G` in columns `1..=n`
/// (other entries not referenced); `u` is `n x 2n` unless `compu` is `None`.
/// Reference: Req: SSS-MB04ZD, plans/20261218_173616_complete-slicot-port.md
pub fn mb04zd(compu: Compu, mut a: MatMut<'_, f64>, mut qg: MatMut<'_, f64>, mut u: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if qg.shape() != (n, n + 1) {
        return Err(Error::IllegalArgument("QG"));
    }
    if compu != Compu::None && u.shape() != (n, 2 * n) {
        return Err(Error::IllegalArgument("U"));
    }
    if n == 0 {
        return Ok(());
    }
    let form = compu == Compu::Form;
    let accum = compu == Compu::Accumulate;
    for j in 1..n {
        let nj = n - j;
        // Column j of Q (full symmetric), 0-based entries.
        let qc = col((0..n).map(|k| if k < j - 1 { qg[(j - 1, k)] } else { qg[(k, j - 1)] }));
        let aj = col((0..n).map(|k| a[(k, j - 1)]));
        let mut x = Col::<f64>::zeros(nj);
        dgemv(Trans::Yes, -1.0, a.as_ref().submatrix(0, j, n, nj), qc.as_ref(), 0.0, x.as_mut());
        dgemv(Trans::No, 1.0, qg.as_ref().submatrix(j, 0, nj, j), aj.as_ref().subrows(0, j), 1.0, x.as_mut());
        dsymv(Uplo::Lower, 1.0, qg.as_ref().submatrix(j, j, nj, nj), aj.as_ref().subrows(j, nj), 1.0, x.as_mut());
        let mut alpha = x[0];
        let tau = dlarfg(&mut alpha, x.as_mut().subrows_mut(1, nj - 1));
        let y = alpha;
        x[0] = 1.0;
        reflect(j, &x, tau, &mut a, &mut qg);
        if form {
            for i in 0..nj {
                u[(j + i, j - 1)] = x[i];
            }
            u[(j, j - 1)] = tau;
        } else if accum {
            dlarf(Side::Right, x.as_ref(), tau, u.as_mut().submatrix_mut(0, j, n, nj));
            dlarf(Side::Right, x.as_ref(), tau, u.as_mut().submatrix_mut(0, n + j, n, nj));
        }
        // Givens rotation between the first and second halves.
        let xs = (0..j).map(|k| qg[(k, j + 1)] * qg[(j - 1, k)]).sum::<f64>()
            + (0..nj).map(|k| qg[(j, j + 1 + k)] * qg[(j + k, j - 1)]).sum::<f64>()
            + (0..n).map(|k| a[(j, k)] * a[(k, j - 1)]).sum::<f64>();
        let (c, s, _) = dlartg(xs, y);
        for k in 0..j {
            let (mut p, mut q) = (a[(j, k)], qg[(j, k)]);
            rot_pair(&mut p, &mut q, c, s);
            a[(j, k)] = p;
            qg[(j, k)] = q;
            let (mut p, mut q) = (a[(k, j)], qg[(k, j + 1)]);
            rot_pair(&mut p, &mut q, c, s);
            a[(k, j)] = p;
            qg[(k, j + 1)] = q;
        }
        for k in 1..nj {
            let (mut p, mut q) = (a[(j, j + k)], qg[(j + k, j)]);
            rot_pair(&mut p, &mut q, c, s);
            a[(j, j + k)] = p;
            qg[(j + k, j)] = q;
            let (mut p, mut q) = (a[(j + k, j)], qg[(j, j + 1 + k)]);
            rot_pair(&mut p, &mut q, c, s);
            a[(j + k, j)] = p;
            qg[(j, j + 1 + k)] = q;
        }
        let (mut t11, mut t12, mut t21) = (a[(j, j)], qg[(j, j + 1)], qg[(j, j)]);
        let mut t22 = -t11;
        rot_pair(&mut t11, &mut t12, c, s);
        rot_pair(&mut t21, &mut t22, c, s);
        rot_pair(&mut t11, &mut t21, c, s);
        rot_pair(&mut t12, &mut t22, c, s);
        a[(j, j)] = t11;
        qg[(j, j + 1)] = t12;
        qg[(j, j)] = t21;
        if form {
            u[(j - 1, j - 1)] = c;
            u[(j - 1, n + j - 1)] = s;
        } else if accum {
            for k in 0..n {
                let (mut p, mut q) = (u[(k, j)], u[(k, n + j)]);
                rot_pair(&mut p, &mut q, c, s);
                u[(k, j)] = p;
                u[(k, n + j)] = q;
            }
        }
        // Second reflector.
        let aj = col((0..n).map(|k| a[(k, j - 1)]));
        let qr = col((0..j).map(|k| qg[(j - 1, k)]));
        let ql = col((0..nj).map(|k| qg[(j + k, j - 1)]));
        let mut x = Col::<f64>::zeros(nj);
        dgemv(Trans::No, 1.0, a.as_ref().submatrix(j, 0, nj, n), aj.as_ref(), 0.0, x.as_mut());
        dgemv(Trans::Yes, 1.0, qg.as_ref().submatrix(0, j + 1, j, nj), qr.as_ref(), 1.0, x.as_mut());
        dsymv(Uplo::Upper, 1.0, qg.as_ref().submatrix(j, j + 1, nj, nj), ql.as_ref(), 1.0, x.as_mut());
        let mut alpha = x[0];
        let tau = dlarfg(&mut alpha, x.as_mut().subrows_mut(1, nj - 1));
        x[0] = 1.0;
        reflect(j, &x, tau, &mut a, &mut qg);
        if form {
            for i in 0..nj {
                u[(j + i, n + j - 1)] = x[i];
            }
            u[(j, n + j - 1)] = tau;
        } else if accum {
            dlarf(Side::Right, x.as_ref(), tau, u.as_mut().submatrix_mut(0, j, n, nj));
            dlarf(Side::Right, x.as_ref(), tau, u.as_mut().submatrix_mut(0, n + j, n, nj));
        }
    }
    if form {
        for j in (1..n).rev() {
            let nj = n - j;
            u.as_mut().col_mut(j).fill(0.0);
            u[(j, j)] = 1.0;
            u.as_mut().col_mut(n + j).fill(0.0);
            let tau = u[(j, n + j - 1)];
            u[(j, n + j - 1)] = 1.0;
            let v = col((0..nj).map(|i| u[(j + i, n + j - 1)]));
            dlarf(Side::Left, v.as_ref(), tau, u.as_mut().submatrix_mut(j, j, nj, nj));
            dlarf(Side::Left, v.as_ref(), tau, u.as_mut().submatrix_mut(j, n + j, nj, nj));
            let (c, s) = (u[(j - 1, j - 1)], u[(j - 1, n + j - 1)]);
            for k in 0..nj {
                let (mut p, mut q) = (u[(j, j + k)], u[(j, n + j + k)]);
                rot_pair(&mut p, &mut q, c, s);
                u[(j, j + k)] = p;
                u[(j, n + j + k)] = q;
            }
            let tau = u[(j, j - 1)];
            u[(j, j - 1)] = 1.0;
            let v = col((0..nj).map(|i| u[(j + i, j - 1)]));
            dlarf(Side::Left, v.as_ref(), tau, u.as_mut().submatrix_mut(j, j, nj, nj));
            dlarf(Side::Left, v.as_ref(), tau, u.as_mut().submatrix_mut(j, n + j, nj, nj));
        }
        u.as_mut().col_mut(0).fill(0.0);
        u[(0, 0)] = 1.0;
        u.as_mut().col_mut(n).fill(0.0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn ham(a: &Mat<f64>, qg: &Mat<f64>) -> Mat<f64> {
        let n = a.nrows();
        Mat::from_fn(2 * n, 2 * n, |i, k| match (i < n, k < n) {
            (true, true) => a[(i, k)],
            (true, false) => {
                let (r, c) = (i.min(k - n), i.max(k - n));
                qg[(r, c + 1)]
            }
            (false, true) => {
                let (r, c) = ((i - n).max(k), (i - n).min(k));
                qg[(r, c)]
            }
            (false, false) => -a[(k - n, i - n)],
        })
    }

    #[test]
    fn similarity_and_form() {
        let a0 = mat![[1.0, 2.0, 3.0, 0.5], [4.0, 5.0, 6.0, 1.0], [7.0, 8.0, 9.0, 2.0], [1.0, 0.0, 2.0, 3.0]];
        let qg0 = Mat::from_fn(4, 5, |i, j| 1.0 + (i * 5 + j) as f64 / 7.0);
        let h0 = ham(&a0, &qg0);
        let (mut a, mut qg) = (a0.clone(), qg0.clone());
        let mut u = Mat::<f64>::zeros(4, 8);
        mb04zd(Compu::Form, a.as_mut(), qg.as_mut(), u.as_mut()).unwrap();
        let h = ham(&a, &qg);
        let n = 4;
        let s = Mat::from_fn(8, 8, |i, k| match (i < n, k < n) {
            (true, true) => u[(i, k)],
            (true, false) => u[(i, k)],
            (false, true) => -u[(i - n, k + n)],
            (false, false) => u[(i - n, k - n)],
        });
        let r: Mat<f64> = s.transpose() * &h0 * &s;
        assert!((&r - &h).norm_max() < 1e-10);
        let h2: Mat<f64> = &h * &h;
        for i in 0..n {
            for k in 0..n {
                assert!(h2[(n + i, k)].abs() < 1e-10);
                if i > k + 1 {
                    assert!(h2[(i, k)].abs() < 1e-10);
                }
            }
        }
        // Accumulating from the identity gives the same U.
        let (mut a2, mut qg2) = (a0.clone(), qg0.clone());
        let mut u2 = Mat::from_fn(4, 8, |i, k| if i == k { 1.0 } else { 0.0 });
        mb04zd(Compu::Accumulate, a2.as_mut(), qg2.as_mut(), u2.as_mut()).unwrap();
        assert!((&u2 - &u).norm_max() < 1e-12);
    }
}
