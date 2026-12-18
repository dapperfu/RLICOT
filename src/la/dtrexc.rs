//! DTREXC: reorder a real Schur form so the block at `ifst` moves to `ilst`,
//! ported from reference LAPACK.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dlaexc::dlaexc;
use faer::MatMut;

/// Result of [`dtrexc`] (0-based indices).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dtrexc {
    /// `ifst` adjusted to the first row of its block.
    pub ifst: usize,
    /// Final position of the moved block (where it stopped on failure).
    pub ilst: usize,
    /// LAPACK INFO = 1: two adjacent blocks were too close to swap.
    pub failed: bool,
}

/// DTREXC: move the diagonal block of `t` starting at row `ifst` to row
/// `ilst` (0-based) by orthogonal similarity; Q (if given) is updated as
/// `Q <- Q Z`. Requires `ifst, ilst < n`.
pub fn dtrexc(mut t: MatMut<'_, f64>, mut q: Option<MatMut<'_, f64>>, ifst: usize, ilst: usize) -> Dtrexc {
    let n = t.nrows();
    let mut res = Dtrexc { ifst, ilst, failed: false };
    if n <= 1 {
        return res;
    }
    let mut ifst = ifst;
    let mut ilst = ilst;
    if ifst > 0 && t[(ifst, ifst - 1)] != 0.0 {
        ifst -= 1;
    }
    let mut nbf = if ifst + 1 < n && t[(ifst + 1, ifst)] != 0.0 { 2 } else { 1 };
    if ilst > 0 && t[(ilst, ilst - 1)] != 0.0 {
        ilst -= 1;
    }
    let nbl = if ilst + 1 < n && t[(ilst + 1, ilst)] != 0.0 { 2 } else { 1 };
    res.ifst = ifst;
    if ifst == ilst {
        res.ilst = ilst;
        return res;
    }
    macro_rules! exc {
        ($j:expr, $n1:expr, $n2:expr) => {
            dlaexc(t.as_mut(), q.as_mut().map(|m| m.as_mut()), $j, $n1, $n2)
        };
    }
    let mut here = ifst;
    if ifst < ilst {
        if nbf == 2 && nbl == 1 {
            ilst -= 1;
        }
        if nbf == 1 && nbl == 2 {
            ilst += 1;
        }
        loop {
            if nbf <= 2 {
                let nbnext = if here + nbf + 1 < n && t[(here + nbf + 1, here + nbf)] != 0.0 { 2 } else { 1 };
                if !exc!(here, nbf, nbnext) {
                    return Dtrexc { ifst, ilst: here, failed: true };
                }
                here += nbnext;
                if nbf == 2 && t[(here + 1, here)] == 0.0 {
                    nbf = 3;
                }
            } else {
                let mut nbnext = if here + 3 < n && t[(here + 3, here + 2)] != 0.0 { 2 } else { 1 };
                if !exc!(here + 1, 1, nbnext) {
                    return Dtrexc { ifst, ilst: here, failed: true };
                }
                if nbnext == 1 {
                    exc!(here, 1, nbnext);
                    here += 1;
                } else {
                    if t[(here + 2, here + 1)] == 0.0 {
                        nbnext = 1;
                    }
                    if nbnext == 2 {
                        if !exc!(here, 1, nbnext) {
                            return Dtrexc { ifst, ilst: here, failed: true };
                        }
                        here += 2;
                    } else {
                        exc!(here, 1, 1);
                        exc!(here + 1, 1, 1);
                        here += 2;
                    }
                }
            }
            if here >= ilst {
                break;
            }
        }
    } else {
        loop {
            if nbf <= 2 {
                let nbnext = if here >= 2 && t[(here - 1, here - 2)] != 0.0 { 2 } else { 1 };
                if !exc!(here - nbnext, nbnext, nbf) {
                    return Dtrexc { ifst, ilst: here, failed: true };
                }
                here -= nbnext;
                if nbf == 2 && t[(here + 1, here)] == 0.0 {
                    nbf = 3;
                }
            } else {
                let mut nbnext = if here >= 2 && t[(here - 1, here - 2)] != 0.0 { 2 } else { 1 };
                if !exc!(here - nbnext, nbnext, 1) {
                    return Dtrexc { ifst, ilst: here, failed: true };
                }
                if nbnext == 1 {
                    exc!(here, nbnext, 1);
                    here -= 1;
                } else {
                    if t[(here, here - 1)] == 0.0 {
                        nbnext = 1;
                    }
                    if nbnext == 2 {
                        if !exc!(here - 1, 2, 1) {
                            return Dtrexc { ifst, ilst: here, failed: true };
                        }
                        here -= 2;
                    } else {
                        exc!(here, 1, 1);
                        exc!(here - 1, 1, 1);
                        here -= 2;
                    }
                }
            }
            if here <= ilst {
                break;
            }
        }
    }
    Dtrexc { ifst, ilst: here, failed: false }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn run(t0: &Mat<f64>, ifst: usize, ilst: usize) -> (Mat<f64>, Dtrexc) {
        let n = t0.nrows();
        let mut t = t0.clone();
        let mut q = Mat::<f64>::identity(n, n);
        let r = dtrexc(t.as_mut(), Some(q.as_mut()), ifst, ilst);
        assert!(!r.failed);
        let b: Mat<f64> = &q * &t * q.transpose();
        for i in 0..n {
            for j in 0..n {
                assert!((b[(i, j)] - t0[(i, j)]).abs() < 1e-12);
            }
        }
        (t, r)
    }

    #[test]
    fn moves_blocks() {
        // Blocks: 1x1 (4), 2x2 (2 +- i), 1x1 (-1).
        let t0 = mat![
            [4.0, 1.0, 2.0, 3.0],
            [0.0, 2.0, 1.0, 1.0],
            [0.0, -1.0, 2.0, 5.0],
            [0.0, 0.0, 0.0, -1.0],
        ];
        let (t, r) = run(&t0, 3, 0);
        assert_eq!(r.ilst, 0);
        assert!((t[(0, 0)] + 1.0).abs() < 1e-12);
        let (t, r) = run(&t0, 0, 3);
        assert_eq!(r.ilst, 3);
        assert!((t[(3, 3)] - 4.0).abs() < 1e-12);
        let (t, r) = run(&t0, 2, 0);
        assert_eq!(r.ilst, 0);
        assert!((t[(0, 0)] - 2.0).abs() < 1e-12 && t[(1, 0)] != 0.0);
    }
}
