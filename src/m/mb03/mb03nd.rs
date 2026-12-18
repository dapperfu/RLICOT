//! MB03ND: number of singular values of a bidiagonal matrix not above a bound (SSS-MB03ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// MB03ND: counts the singular values of the upper bidiagonal `J` that are
/// `<= theta`, by a Sturm sequence on the squared elements. `q2[i] = J(i,i)^2`
/// (length N), `e2[k] = J(k,k+1)^2` (length at least N-1). `pivmin` is the
/// minimum pivot magnitude (not checked, as in the Fortran). Returns 0 when
/// N = 0 or `theta < 0`.
pub fn mb03nd(theta: f64, q2: &[f64], e2: &[f64], pivmin: f64) -> Result<usize> {
    let n = q2.len();
    if n > 0 && e2.len() < n - 1 {
        return Err(Error::IllegalArgument("E2"));
    }
    if n == 0 || theta < 0.0 {
        return Ok(0);
    }
    let mut numeig = n;
    let t = -theta;
    let clamp = |r: f64| if r.abs() < pivmin { -pivmin } else { r };
    let mut r = clamp(t);
    for j in 0..n - 1 {
        r = clamp(t - q2[j] / r);
        if r > 0.0 {
            numeig -= 1;
        }
        r = clamp(t - e2[j] / r);
        if r > 0.0 {
            numeig -= 1;
        }
    }
    r = clamp(t - q2[n - 1] / r);
    if r > 0.0 {
        numeig -= 1;
    }
    Ok(numeig)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_count() {
        let q2 = [1.0, 4.0, 9.0];
        let e2 = [0.0, 0.0];
        let p = f64::MIN_POSITIVE * 9.0;
        assert_eq!(mb03nd(2.5, &q2, &e2, p).unwrap(), 2);
        assert_eq!(mb03nd(-1.0, &q2, &e2, p).unwrap(), 0);
        assert!(mb03nd(1.0, &q2, &e2[..1], p).is_err());
    }
}
