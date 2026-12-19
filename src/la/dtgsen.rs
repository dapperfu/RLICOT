//! DTGSEN (IJOB = 0, WANTQ = WANTZ = true): reorder a real generalized Schur form.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgges::dgges;
use crate::la::dtgex2::dtgex2;
use faer::MatMut;

/// Result of [`dtgsen`].
#[derive(Debug, Clone)]
pub struct Dtgsen {
    /// Dimension of the selected deflating subspace (M).
    pub m: usize,
    /// Real parts of the eigenvalue numerators of the reordered pair.
    pub alphar: Vec<f64>,
    /// Imaginary parts of the eigenvalue numerators.
    pub alphai: Vec<f64>,
    /// Eigenvalue denominators.
    pub beta: Vec<f64>,
}

fn block_size(a: &MatMut<'_, f64>, k: usize) -> usize {
    if k + 1 < a.nrows() && a[(k + 1, k)] != 0.0 {
        2
    } else {
        1
    }
}

/// Purpose: move the selected eigenvalues of (A, B) to the leading diagonal
/// blocks, updating `q <- q Ql`, `z <- z Zr`, as DGGES with SORT = 'S' needs.
/// Rationale: a selected block is moved up by adjacent swaps (DTGEX2), as in
/// LAPACK DTGEXC/DTGSEN; a complex pair is selected if either of its two
/// `select` entries is true. Negative 1x1 `B(k,k)` are made positive.
/// Constraints: `Error::Computation { info: 1 }` if a swap fails; the pair is
/// then partially reordered.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtgsen(select: &[bool], mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, mut q: MatMut<'_, f64>, mut z: MatMut<'_, f64>) -> Result<Dtgsen> {
    let n = a.nrows();
    if select.len() < n {
        return Err(Error::IllegalArgument("SELECT"));
    }
    let mut ks = 0;
    let mut k = 0;
    while k < n {
        let sz = block_size(&a, k);
        let sel = select[k] || (sz == 2 && select[k + 1]);
        if sel {
            let mut pos = k;
            let mut cur = sz;
            while pos > ks {
                let psz = if pos >= 2 && pos - 2 >= ks && a[(pos - 1, pos - 2)] != 0.0 { 2 } else { 1 };
                if !dtgex2(a.as_mut(), b.as_mut(), q.as_mut(), z.as_mut(), pos - psz, psz, cur) {
                    return Err(Error::Computation { info: 1, reason: "reordering failed: blocks too close to swap" });
                }
                pos -= psz;
                cur = block_size(&a, pos);
                if cur == 1 && sz == 2 {
                    // A complex pair split into two real eigenvalues; move both.
                    cur = 2;
                }
            }
            ks += cur;
        }
        k += sz;
    }
    let mut alphar = vec![0.0; n];
    let mut alphai = vec![0.0; n];
    let mut beta = vec![0.0; n];
    let mut k = 0;
    while k < n {
        if block_size(&a, k) == 2 {
            let mut s = a.as_ref().submatrix(k, k, 2, 2).to_owned();
            let mut t = b.as_ref().submatrix(k, k, 2, 2).to_owned();
            let g = dgges(s.as_mut(), t.as_mut())?;
            alphar[k..k + 2].copy_from_slice(&g.alphar);
            alphai[k..k + 2].copy_from_slice(&g.alphai);
            beta[k..k + 2].copy_from_slice(&g.beta);
            k += 2;
        } else {
            if b[(k, k)] < 0.0 {
                for j in 0..n {
                    a[(k, j)] = -a[(k, j)];
                    b[(k, j)] = -b[(k, j)];
                    q[(j, k)] = -q[(j, k)];
                }
            }
            alphar[k] = a[(k, k)];
            beta[k] = b[(k, k)];
            k += 1;
        }
    }
    Ok(Dtgsen { m: ks, alphar, alphai, beta })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn moves_selected_to_front() {
        let a0 = mat![[1.0, 2.0, 3.0, 1.0], [0.0, 5.0, 1.0, 2.0], [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, -3.0, 1.0]];
        let b0 = mat![[1.0, 1.0, 0.5, 0.0], [0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let (mut q, mut z) = (Mat::<f64>::identity(4, 4), Mat::<f64>::identity(4, 4));
        let r = dtgsen(&[false, true, true, false], a.as_mut(), b.as_mut(), q.as_mut(), z.as_mut()).unwrap();
        assert_eq!(r.m, 3);
        assert!((r.alphar[0] / r.beta[0] - 5.0).abs() < 1e-10);
        assert!((r.alphar[1] / r.beta[1] - 1.0).abs() < 1e-10 && r.alphai[1].abs() > 0.1);
        assert!((r.alphar[3] / r.beta[3] - 1.0).abs() < 1e-10 && r.alphai[3] == 0.0);
        assert!((&q * &a * z.transpose() - &a0).norm_l2() < 1e-10);
        assert!((&q * &b * z.transpose() - &b0).norm_l2() < 1e-10);
    }
}
