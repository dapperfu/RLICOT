//! MB03SD: eigenvalues of a square-reduced Hamiltonian matrix (SSS-MB03SD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::ma01::ma01ad;
use faer::{Mat, MatRef};

/// JOBSCL: whether A'' is balanced (scaled) before its eigenvalues are found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jobscl {
    /// 'N': no balancing.
    None,
    /// 'S': equilibrate rows and columns of A''.
    Scale,
}

/// Purpose: eigenvalues of `H' = [A' G'; Q' -A'^T]` as square roots of the
/// eigenvalues of `A'' = A'^2 + G'Q'`.
/// Rationale: faer's general eigenvalue solver replaces DGEBAL/DHSEQR; it
/// balances internally, so `Jobscl::Scale` only clears the entries of A''
/// below the subdiagonal, as the Fortran does.
/// Reference: Req: SSS-MB03SD, plans/20261218_173616_complete-slicot-port.md
///
/// `qg` is N-by-(N+1): the lower triangle of columns 0..N holds Q', the upper
/// triangle of columns 1..N+1 holds G'. Returns `(wr, wi)`, the N eigenvalues
/// with non-negative real part, sorted as documented (decreasing real part;
/// zero real parts by decreasing imaginary part).
pub fn mb03sd(jobscl: Jobscl, a: MatRef<'_, f64>, qg: MatRef<'_, f64>) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if qg.nrows() != n || qg.ncols() != n + 1 {
        return Err(Error::IllegalArgument("QG"));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let q = Mat::<f64>::from_fn(n, n, |i, j| if i >= j { qg[(i, j)] } else { qg[(j, i)] });
    let g = Mat::<f64>::from_fn(n, n, |i, j| if i <= j { qg[(i, j + 1)] } else { qg[(j, i + 1)] });
    let mut h: Mat<f64> = &g * &q + a * a;
    if jobscl == Jobscl::Scale {
        for j in 0..n {
            for i in j + 2..n {
                h[(i, j)] = 0.0;
            }
        }
    }
    let ev = h
        .eigenvalues()
        .map_err(|_| Error::Computation { info: 1, reason: "the eigenvalue iteration failed to converge" })?;
    let mut wr: Vec<f64> = ev.iter().map(|z| z.re).collect();
    let mut wi: Vec<f64> = ev.iter().map(|z| z.im).collect();
    // DHSEQR order: each complex pair with positive imaginary part first.
    let mut i = 0;
    while i + 1 < n {
        if wi[i] != 0.0 && wi[i + 1] == -wi[i] && wr[i] == wr[i + 1] {
            if wi[i] < 0.0 {
                wi.swap(i, i + 1);
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    for k in 0..n {
        let (x, y) = ma01ad(wr[k], wi[k]);
        wr[k] = x;
        wi[k] = y;
    }
    // Bubble sort of the Fortran (stable for equal nonzero real parts).
    for m in (1..=n).rev() {
        let mut sorted = true;
        for k in 0..m - 1 {
            if wr[k] < wr[k + 1] || (wr[k] == 0.0 && wr[k + 1] == 0.0 && wi[k] < wi[k + 1]) {
                wr.swap(k, k + 1);
                wi.swap(k, k + 1);
                sorted = false;
            }
        }
        if sorted {
            break;
        }
    }
    Ok((wr, wi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_hamiltonian() {
        // H = [A 0; 0 -A^T] with A = diag(3, -1, 0): eigenvalues +-3, +-1, 0.
        let a = mat![[3.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]];
        let qg = Mat::<f64>::zeros(3, 4);
        let (wr, wi) = mb03sd(Jobscl::None, a.as_ref(), qg.as_ref()).unwrap();
        assert!((wr[0] - 3.0).abs() < 1e-14 && (wr[1] - 1.0).abs() < 1e-14 && wr[2].abs() < 1e-7);
        assert!(wi.iter().all(|v| v.abs() < 1e-7));
        assert!(mb03sd(Jobscl::None, a.as_ref(), Mat::<f64>::zeros(3, 3).as_ref()).is_err());
    }
}
