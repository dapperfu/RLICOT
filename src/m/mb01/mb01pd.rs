//! MB01PD: scale a matrix into, or back from, a safe norm range (SSS-MB01PD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use super::mb01qd::{mb01qd, MatType};
use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use faer::MatMut;

/// Direction of MB01PD (Fortran SCUN = 'S' or 'U').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleDir {
    Scale,
    Undo,
}

/// MB01PD: if `anrm` (a norm of the `m x n` matrix stored in `a`) is below
/// `SAFE_MIN/PRECISION` or above its reciprocal, scale `a` so the norm sits at
/// that bound (`Scale`), or reverse that scaling (`Undo`). `nrows` holds
/// diagonal block sizes, summing to `min(m, n)`, or is empty.
pub fn mb01pd(dir: ScaleDir, ty: MatType, anrm: f64, nrows: &[usize], a: MatMut<'_, f64>) -> Result<()> {
    let n = a.ncols();
    let m = match ty {
        MatType::Band { m, .. } => m,
        MatType::SymBandLower { .. } | MatType::SymBandUpper { .. } => n,
        _ => a.nrows(),
    };
    let mn = m.min(n);
    if anrm < 0.0 {
        return Err(Error::IllegalArgument("ANRM"));
    }
    if !nrows.is_empty() && nrows.iter().sum::<usize>() != mn {
        return Err(Error::IllegalArgument("NROWS"));
    }
    let ok = match ty {
        MatType::SymBandLower { kl: k } | MatType::SymBandUpper { ku: k } => {
            k <= n.saturating_sub(1) && a.nrows() >= k + 1
        }
        MatType::Band { kl, ku, m } => {
            kl <= m.saturating_sub(1) && ku <= n.saturating_sub(1) && a.nrows() >= 2 * kl + ku + 1
        }
        _ => true,
    };
    if !ok {
        return Err(Error::IllegalArgument("KL/KU"));
    }
    if mn == 0 || anrm == 0.0 {
        return Ok(());
    }
    let smlnum = SAFE_MIN / PRECISION;
    let bignum = 1.0 / smlnum;
    let bound = if anrm < smlnum {
        smlnum
    } else if anrm > bignum {
        bignum
    } else {
        return Ok(());
    };
    match dir {
        ScaleDir::Scale => mb01qd(ty, anrm, bound, nrows, a),
        ScaleDir::Undo => mb01qd(ty, bound, anrm, nrows, a),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn scale_and_undo() {
        let tiny = 1e-310;
        let mut a = Mat::from_fn(2, 2, |i, j| if i == j { tiny } else { 0.0 });
        mb01pd(ScaleDir::Scale, MatType::General, tiny, &[], a.as_mut()).unwrap();
        let smlnum = SAFE_MIN / PRECISION;
        assert!((a[(0, 0)] / smlnum - 1.0).abs() < 1e-3);
        mb01pd(ScaleDir::Undo, MatType::General, tiny, &[], a.as_mut()).unwrap();
        assert!((a[(0, 0)] / tiny - 1.0).abs() < 1e-3);
        // In range: unchanged.
        let mut b = Mat::from_fn(2, 2, |_, _| 3.0);
        mb01pd(ScaleDir::Scale, MatType::Upper, 3.0, &[], b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(2, 2, |_, _| 3.0));
        assert!(mb01pd(ScaleDir::Scale, MatType::General, -1.0, &[], b.as_mut()).is_err());
        assert!(mb01pd(ScaleDir::Scale, MatType::Lower, 1.0, &[1], b.as_mut()).is_err());
    }
}
