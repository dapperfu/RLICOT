//! MB01VD: `C = alpha*kron(op(A), op(B)) + beta*C` (SSS-MB01VD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::types::Trans;
use faer::{MatMut, MatRef};

/// MB01VD: Kronecker product update. `op(A)` is `ma x na`, `op(B)` is
/// `mb x nb`; `c` must be at least `ma*mb x na*nb` and only that leading
/// block is used. `alpha == 0` reads neither `a` nor `b`; `beta == 0` does
/// not read `c`. Returns `(mc, nc) = (ma*mb, na*nb)`.
pub fn mb01vd(
    trana: Trans,
    tranb: Trans,
    alpha: f64,
    beta: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<(usize, usize)> {
    let oa = if trana == Trans::Yes { a.transpose() } else { a };
    let ob = if tranb == Trans::Yes { b.transpose() } else { b };
    let (ma, na, mb, nb) = (oa.nrows(), oa.ncols(), ob.nrows(), ob.ncols());
    let (mc, nc) = (ma * mb, na * nb);
    if c.nrows() < mc || c.ncols() < nc {
        return Err(Error::IllegalArgument("C"));
    }
    // Reference: plans/20261219_184953_simd-vectorization.md
    // Reference: plans/20261220_092515_simd-slowdown-fixes.md
    // Each (ia, ja, jb) block is a contiguous mb-long segment of column j of c.
    for ja in 0..na {
        for jb in 0..nb {
            let j = ja * nb + jb;
            let bcol = ob.col(jb);
            for ia in 0..ma {
                let aij = if alpha == 0.0 { 0.0 } else { alpha * oa[(ia, ja)] };
                let mut seg = c.as_mut().col_mut(j).subrows_mut(ia * mb, mb);
                if let Some(bs) = bcol.try_as_col_major() {
                    if let Some(cs) = seg.as_mut().try_as_col_major_mut() {
                        for (ci, bi) in cs.as_slice_mut().iter_mut().zip(bs.as_slice()) {
                            let old = if beta == 0.0 { 0.0 } else { beta * *ci };
                            let prod = if alpha == 0.0 { 0.0 } else { aij * bi };
                            *ci = prod + old;
                        }
                        continue;
                    }
                }
                for i in 0..mb {
                    let old = if beta == 0.0 { 0.0 } else { beta * seg[i] };
                    let prod = if alpha == 0.0 { 0.0 } else { aij * bcol[i] };
                    seg[i] = prod + old;
                }
            }
        }
    }
    Ok((mc, nc))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn kronecker() {
        let a = mat![[1.0, 2.0]];
        let b = mat![[0.0, 5.0], [6.0, 7.0]];
        let mut c = Mat::from_fn(2, 4, |_, _| 1.0);
        let dims = mb01vd(Trans::No, Trans::No, 2.0, 1.0, a.as_ref(), b.as_ref(), c.as_mut()).unwrap();
        assert_eq!(dims, (2, 4));
        assert_eq!(c, mat![[1.0, 11.0, 1.0, 21.0], [13.0, 15.0, 25.0, 29.0]]);
        let mut c = Mat::from_fn(4, 2, |_, _| f64::NAN);
        mb01vd(Trans::Yes, Trans::Yes, 1.0, 0.0, a.as_ref(), b.as_ref(), c.as_mut()).unwrap();
        // kron([1;2], [0 6; 5 7])
        assert_eq!(c, mat![[0.0, 6.0], [5.0, 7.0], [0.0, 12.0], [10.0, 14.0]]);
        assert!(mb01vd(Trans::No, Trans::No, 1.0, 0.0, a.as_ref(), b.as_ref(), Mat::<f64>::zeros(1, 1).as_mut()).is_err());
    }
}
