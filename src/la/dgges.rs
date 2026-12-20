//! DGGES (JOBVSL = JOBVSR = 'V', SORT = 'N'): real generalized Schur form.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::ComputeEigenvectors;
use faer::linalg::gevd::gen_hessenberg::{generalized_hessenberg, generalized_hessenberg_scratch};
use faer::linalg::gevd::qz_real::{hessenberg_to_qz, hessenberg_to_qz_scratch};
use faer::{auto, Col, Mat, MatMut, Par};

/// Generalized eigenvalues and Schur vectors returned by [`dgges`].
#[derive(Debug, Clone)]
pub struct Gges {
    /// Left Schur vectors Q (VSL).
    pub q: Mat<f64>,
    /// Right Schur vectors Z (VSR).
    pub z: Mat<f64>,
    /// Real parts of the eigenvalue numerators.
    pub alphar: Vec<f64>,
    /// Imaginary parts of the eigenvalue numerators.
    pub alphai: Vec<f64>,
    /// Eigenvalue denominators; eigenvalue j is (alphar+i*alphai)/beta.
    pub beta: Vec<f64>,
}

/// Purpose: Aggressive-early-deflation window for faer's blocked QZ.
/// Rationale: faer's default jumps to a 96-wide window at order 590; its AED
/// reordering then dominates (a 1024 pencil took over 200 s, 20 s with this cap).
/// The `n / log2 n` rule used below 590 is kept and capped at 60.
/// Orders 60..150 use window 2, not faer's default 10: on the SG02AD order-128 pencil (n = 64 seed = 4)
/// faer's AED with window 10 returned eigenvalues 2.9e-3 off their exact reciprocal pairing, where LAPACK
/// DHGEQZ (no AED) gives 2e-14 and window 2 passes all 20 comparison seeds.
/// Reference: plans/20261218_173616_complete-slicot-port.md
/// Reference: plans/20261219_221701_debug-ab08nx-mb03wd-sg02ad-ab13cd-ab13dd.md
extern "C" fn qz_deflation_window(n: usize, _active: usize) -> usize {
    match n {
        0..30 => 2,
        30..60 => 4,
        60..150 => 2,
        _ => ((n as f64 / (n as f64).log2()) as usize).min(60),
    }
}

/// Purpose: DGGES without ordering: `(A, B) <- (Q'*A*Z, Q'*B*Z)` with A upper
/// quasi-triangular (standardized 2x2 blocks, B diagonal there) and B upper triangular.
/// Rationale: faer's QR, generalized Hessenberg and real QZ give the same
/// decomposition as DGEQRF/DGGHRD/DHGEQZ; balancing and scaling are omitted.
/// Constraints: QZ failure (non-finite results) is reported as INFO = N+1.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgges(mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<Gges> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let fail = Error::Computation { info: n as i32 + 1, reason: "QZ iteration failed" };
    if !(a.as_ref().is_all_finite() && b.as_ref().is_all_finite()) {
        return Err(fail);
    }
    let qr = b.as_ref().qr();
    let mut q = qr.compute_Q();
    let r = qr.R();
    let qta = q.transpose() * a.as_ref();
    a.copy_from(&qta);
    b.fill(0.0);
    for j in 0..n {
        for i in 0..=j.min(r.nrows().saturating_sub(1)) {
            b[(i, j)] = r[(i, j)];
        }
    }
    let mut z = Mat::<f64>::identity(n, n);
    let (mut ar, mut ai, mut be) = (Col::<f64>::zeros(n), Col::<f64>::zeros(n), Col::<f64>::zeros(n));
    let hp = auto!(f64);
    let mut sp: faer::linalg::gevd::GeneralizedSchurParams = auto!(f64);
    sp.recommended_deflation_window = qz_deflation_window;
    let req = generalized_hessenberg_scratch::<f64>(n, hp).or(hessenberg_to_qz_scratch::<f64>(n, Par::Seq, sp));
    let mut buf = MemBuffer::new(req);
    let stack = MemStack::new(&mut buf);
    generalized_hessenberg(a.as_mut(), b.as_mut(), Some(q.as_mut()), Some(z.as_mut()), Par::Seq, stack, hp);
    hessenberg_to_qz(
        a.as_mut(),
        b.as_mut(),
        Some(q.as_mut()),
        Some(z.as_mut()),
        ar.as_mut(),
        ai.as_mut(),
        be.as_mut(),
        ComputeEigenvectors::Yes,
        Par::Seq,
        sp,
        stack,
    );
    eigenvalues_from_schur(a.as_ref(), b.as_ref(), &mut ar, &mut ai, &mut be);
    let res = Gges {
        alphar: (0..n).map(|i| ar[i]).collect(),
        alphai: (0..n).map(|i| ai[i]).collect(),
        beta: (0..n).map(|i| be[i]).collect(),
        q,
        z,
    };
    let finite = res.alphar.iter().chain(&res.alphai).chain(&res.beta).all(|x| x.is_finite())
        && a.as_ref().is_all_finite()
        && b.as_ref().is_all_finite();
    if !finite {
        return Err(fail);
    }
    Ok(res)
}

/// Purpose: Recompute ALPHAR, ALPHAI, BETA from the final Schur pair in the
/// LAPACK form: BETA(j) = B(j,j) and, for a 2x2 block, a conjugate pair of
/// ratios with ALPHAI(j) > 0 > ALPHAI(j+1).
/// Rationale: faer reports pair numerators that are not conjugate ratios.
/// Reference: plans/20261218_173616_complete-slicot-port.md
fn eigenvalues_from_schur(a: faer::MatRef<'_, f64>, b: faer::MatRef<'_, f64>, ar: &mut Col<f64>, ai: &mut Col<f64>, be: &mut Col<f64>) {
    let n = a.nrows();
    let mut j = 0;
    while j < n {
        if j + 1 < n && a[(j + 1, j)] != 0.0 {
            let (a11, a12, a21, a22) = (a[(j, j)], a[(j, j + 1)], a[(j + 1, j)], a[(j + 1, j + 1)]);
            let (b11, b12, b22) = (b[(j, j)], b[(j, j + 1)], b[(j + 1, j + 1)]);
            let qa = b11 * b22;
            let qb = a11 * b22 + a22 * b11 - a21 * b12;
            let qc = a11 * a22 - a12 * a21;
            let disc = qb * qb - 4.0 * qa * qc;
            if qa != 0.0 && disc < 0.0 {
                let wr = qb / (2.0 * qa);
                let wi = (-disc).sqrt() / (2.0 * qa.abs());
                ar[j] = wr * b11;
                ar[j + 1] = wr * b22;
                ai[j] = wi * b11.abs();
                ai[j + 1] = -wi * b22.abs();
                be[j] = b11;
                be[j + 1] = b22;
            }
            j += 2;
        } else {
            ar[j] = a[(j, j)];
            ai[j] = 0.0;
            be[j] = b[(j, j)];
            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schur_form_and_eigenvalues() {
        let n = 5;
        let a0 = Mat::from_fn(n, n, |i, j| ((i * 3 + j * 5) % 7) as f64 - 3.0 + if i == j { 0.5 } else { 0.0 });
        let b0 = Mat::from_fn(n, n, |i, j| if i == j { 2.0 + i as f64 } else { ((i + 2 * j) % 3) as f64 * 0.3 });
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let g = dgges(a.as_mut(), b.as_mut()).unwrap();
        let tol = 1e-12 * (1.0 + a0.norm_l2() + b0.norm_l2());
        assert!((g.q.transpose() * &a0 * &g.z - &a).norm_l2() < tol);
        assert!((g.q.transpose() * &b0 * &g.z - &b).norm_l2() < tol);
        assert!((g.q.transpose() * &g.q - Mat::<f64>::identity(n, n)).norm_l2() < 1e-13);
        for j in 0..n {
            for i in j + 1..n {
                assert_eq!(b[(i, j)], 0.0);
                if i > j + 1 {
                    assert_eq!(a[(i, j)], 0.0);
                }
            }
        }
        // Product of eigenvalues equals det(A0)/det(B0).
        let mut re = 1.0;
        let mut im = 0.0;
        for j in 0..n {
            let (x, y) = (g.alphar[j] / g.beta[j], g.alphai[j] / g.beta[j]);
            (re, im) = (re * x - im * y, re * y + im * x);
        }
        let det = a0.determinant() / b0.determinant();
        assert!((re - det).abs() < 1e-10 * det.abs().max(1.0) && im.abs() < 1e-10 * det.abs().max(1.0));
        assert!(dgges(Mat::<f64>::zeros(2, 3).as_mut(), Mat::<f64>::zeros(2, 2).as_mut()).is_err());
    }
}
