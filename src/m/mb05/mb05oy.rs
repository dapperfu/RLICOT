//! MB05OY: undo DGEBAL balancing (permutations and scalings) on a matrix (SSS-MB05OY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatMut;

/// Which DGEBAL transformations to undo (DGEBAL/MB05OY JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalanceJob {
    /// 'N': do nothing.
    None,
    /// 'P': permutation only.
    Permute,
    /// 'S': scaling only.
    Scale,
    /// 'B': both permutation and scaling.
    Both,
}

/// MB05OY: back-transform `a` (N-by-N) for the balancing described by
/// `low`, `igh` and `scale` from DGEBAL. Indices are 0-based: `low <= igh < n`
/// (ignored when n = 0), and permutation entries `scale[i]` for `i` outside
/// `low..=igh` hold the 0-based row/column index swapped with `i`.
///
/// Purpose: Port of SLICOT MB05OY.
/// Reference: Req: SSS-MB05OY, plans/20261218_173616_complete-slicot-port.md
pub fn mb05oy(job: BalanceJob, low: usize, igh: usize, mut a: MatMut<'_, f64>, scale: &[f64]) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if n == 0 {
        return Ok(());
    }
    if low >= n {
        return Err(Error::IllegalArgument("LOW"));
    }
    if igh < low || igh >= n {
        return Err(Error::IllegalArgument("IGH"));
    }
    if scale.len() < n {
        return Err(Error::IllegalArgument("SCALE"));
    }
    if job == BalanceJob::None {
        return Ok(());
    }
    if job != BalanceJob::Permute && igh != low {
        for i in low..=igh {
            for j in 0..n {
                a[(i, j)] *= scale[i];
            }
        }
        for j in low..=igh {
            let s = 1.0 / scale[j];
            for i in 0..n {
                a[(i, j)] *= s;
            }
        }
    }
    if job != BalanceJob::Scale {
        for ii in 0..n {
            if ii >= low && ii <= igh {
                continue;
            }
            // Rows above LOW are undone in reverse order, as in the Fortran loop 60.
            let i = if ii < low { low - 1 - ii } else { ii };
            let k = scale[i] as usize;
            if k != i {
                for j in 0..n {
                    let t = a[(i, j)];
                    a[(i, j)] = a[(k, j)];
                    a[(k, j)] = t;
                }
                for r in 0..n {
                    let t = a[(r, i)];
                    a[(r, i)] = a[(r, k)];
                    a[(r, k)] = t;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scale_and_permute() {
        let mut a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        // Scaling of rows/cols 1..=2 by D = diag(1, 2, 4): A <- D A D^-1.
        let scale = [2.0, 2.0, 4.0];
        mb05oy(BalanceJob::Scale, 1, 2, a.as_mut(), &scale).unwrap();
        assert_eq!(a, mat![[1.0, 1.0, 0.75], [8.0, 5.0, 3.0], [28.0, 16.0, 9.0]]);
        // Permutation: index 0 swapped with 2.
        let mut b = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        mb05oy(BalanceJob::Permute, 1, 2, b.as_mut(), &scale).unwrap();
        assert_eq!(b, mat![[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]);
        assert!(mb05oy(BalanceJob::Both, 2, 1, b.as_mut(), &scale).is_err());
    }
}
