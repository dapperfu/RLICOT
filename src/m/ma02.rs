//! MA02: matrix manipulation utilities (transpose, reverse, pack, swap).
//! Indices are 0-based. Reference: plans/20261218_165926_crate-setup-aux-and-ma-routines.md

use crate::error::{Error, Result};
use faer::{MatMut, MatRef};
pub use crate::types::{Part, Side, Uplo};

/// MA02AD: store the transpose of `a` (or of its upper/lower trapezoid) into `b` (SSS-MA02AD).
pub fn ma02ad(job: Part, a: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.nrows() < n || b.ncols() < m {
        return Err(Error::IllegalArgument("B"));
    }
    for j in 0..n {
        let rows = match job {
            Part::Upper => 0..(j + 1).min(m),
            Part::Lower => j.min(m)..m,
            Part::Full => 0..m,
        };
        for i in rows {
            b[(j, i)] = a[(i, j)];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests_ma02ad {
    use super::*;
    use faer::Mat;

    #[test]
    fn transpose_parts() {
        let a = Mat::from_fn(2, 3, |i, j| (10 * i + j + 1) as f64);
        let mut b = Mat::<f64>::zeros(3, 2);
        ma02ad(Part::Full, a.as_ref(), b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 2, |i, j| a[(j, i)]));
        let mut b = Mat::<f64>::zeros(3, 2);
        ma02ad(Part::Upper, a.as_ref(), b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 2, |i, j| if j <= i { a[(j, i)] } else { 0.0 }));
        let mut b = Mat::<f64>::zeros(3, 2);
        ma02ad(Part::Lower, a.as_ref(), b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 2, |i, j| if j >= i { a[(j, i)] } else { 0.0 }));
        assert!(ma02ad(Part::Full, a.as_ref(), Mat::<f64>::zeros(2, 2).as_mut()).is_err());
    }
}

/// MA02BD: reverse the row order (`Left`), column order (`Right`) or both of `a` (SSS-MA02BD).
pub fn ma02bd(side: Side, mut a: MatMut<'_, f64>) {
    let (m, n) = (a.nrows(), a.ncols());
    if side != Side::Right {
        for j in 0..n {
            for i in 0..m / 2 {
                let t = a[(i, j)];
                a[(i, j)] = a[(m - 1 - i, j)];
                a[(m - 1 - i, j)] = t;
            }
        }
    }
    if side != Side::Left {
        for i in 0..m {
            for j in 0..n / 2 {
                let t = a[(i, j)];
                a[(i, j)] = a[(i, n - 1 - j)];
                a[(i, n - 1 - j)] = t;
            }
        }
    }
}

#[cfg(test)]
mod tests_ma02bd {
    use super::*;
    use faer::Mat;

    #[test]
    fn reverse() {
        let a = Mat::from_fn(3, 4, |i, j| (10 * i + j) as f64);
        let mut b = a.clone();
        ma02bd(Side::Left, b.as_mut());
        assert_eq!(b, Mat::from_fn(3, 4, |i, j| a[(2 - i, j)]));
        let mut b = a.clone();
        ma02bd(Side::Right, b.as_mut());
        assert_eq!(b, Mat::from_fn(3, 4, |i, j| a[(i, 3 - j)]));
        let mut b = a.clone();
        ma02bd(Side::Both, b.as_mut());
        assert_eq!(b, Mat::from_fn(3, 4, |i, j| a[(2 - i, 3 - j)]));
    }
}

/// MA02CD: pertranspose the central band of square `a`, i.e. swap
/// `a[(p, q)]` with `a[(n-1-q, n-1-p)]` on the diagonal, the first `kl`
/// subdiagonals and the first `ku` superdiagonals (SSS-MA02CD).
pub fn ma02cd(kl: usize, ku: usize, mut a: MatMut<'_, f64>) -> Result<()> {
    let n = a.ncols();
    if a.nrows() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if n <= 1 {
        return Ok(());
    }
    let mut swap = |p: usize, q: usize| {
        let t = a[(p, q)];
        a[(p, q)] = a[(n - 1 - q, n - 1 - p)];
        a[(n - 1 - q, n - 1 - p)] = t;
    };
    for i in 1..=kl.min(n - 2) {
        for k in 0..(n - i) / 2 {
            swap(i + k, k);
        }
    }
    for i in 1..=ku.min(n - 2) {
        for k in 0..(n - i) / 2 {
            swap(k, i + k);
        }
    }
    for k in 0..n / 2 {
        swap(k, k);
    }
    Ok(())
}

#[cfg(test)]
mod tests_ma02cd {
    use super::*;
    use faer::Mat;

    #[test]
    fn pertranspose() {
        for n in 1..6 {
            let a = Mat::from_fn(n, n, |i, j| (10 * i + j) as f64);
            let mut b = a.clone();
            ma02cd(n, n, b.as_mut()).unwrap();
            assert_eq!(b, Mat::from_fn(n, n, |i, j| a[(n - 1 - j, n - 1 - i)]));
        }
        // Band only: kl = 1, ku = 0 leaves the superdiagonals untouched.
        let n = 5;
        let a = Mat::from_fn(n, n, |i, j| (10 * i + j) as f64);
        let mut b = a.clone();
        ma02cd(1, 0, b.as_mut()).unwrap();
        let exp = Mat::from_fn(n, n, |i, j| {
            if i == j || i == j + 1 { a[(n - 1 - j, n - 1 - i)] } else { a[(i, j)] }
        });
        assert_eq!(b, exp);
    }
}

/// MA02DD (JOB = 'P'): pack the `uplo` triangle of square `a` column-wise into `ap` (SSS-MA02DD).
pub fn ma02dd_pack(uplo: Uplo, a: MatRef<'_, f64>, ap: &mut [f64]) -> Result<()> {
    let n = a.ncols();
    if a.nrows() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if ap.len() < n * (n + 1) / 2 {
        return Err(Error::IllegalArgument("AP"));
    }
    let mut ij = 0;
    for j in 0..n {
        let rows = match uplo {
            Uplo::Upper => 0..j + 1,
            Uplo::Lower => j..n,
        };
        for i in rows {
            ap[ij] = a[(i, j)];
            ij += 1;
        }
    }
    Ok(())
}

/// MA02DD (JOB = 'U'): unpack `ap` column-wise into the `uplo` triangle of square `a` (SSS-MA02DD).
pub fn ma02dd_unpack(uplo: Uplo, ap: &[f64], mut a: MatMut<'_, f64>) -> Result<()> {
    let n = a.ncols();
    if a.nrows() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if ap.len() < n * (n + 1) / 2 {
        return Err(Error::IllegalArgument("AP"));
    }
    let mut ij = 0;
    for j in 0..n {
        let rows = match uplo {
            Uplo::Upper => 0..j + 1,
            Uplo::Lower => j..n,
        };
        for i in rows {
            a[(i, j)] = ap[ij];
            ij += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests_ma02dd {
    use super::*;
    use faer::Mat;

    #[test]
    fn pack_unpack() {
        let a = Mat::from_fn(3, 3, |i, j| (10 * i + j) as f64);
        let mut ap = [0.0; 6];
        ma02dd_pack(Uplo::Upper, a.as_ref(), &mut ap).unwrap();
        assert_eq!(ap, [0.0, 1.0, 11.0, 2.0, 12.0, 22.0]);
        ma02dd_pack(Uplo::Lower, a.as_ref(), &mut ap).unwrap();
        assert_eq!(ap, [0.0, 10.0, 20.0, 11.0, 21.0, 22.0]);
        let mut b = Mat::<f64>::zeros(3, 3);
        ma02dd_unpack(Uplo::Lower, &ap, b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 3, |i, j| if i >= j { a[(i, j)] } else { 0.0 }));
        assert!(ma02dd_pack(Uplo::Lower, a.as_ref(), &mut [0.0; 5]).is_err());
    }
}

/// MA02ED: complete symmetric `a` from its `uplo` triangle (SSS-MA02ED).
pub fn ma02ed(uplo: Uplo, mut a: MatMut<'_, f64>) -> Result<()> {
    let n = a.ncols();
    if a.nrows() != n {
        return Err(Error::IllegalArgument("A"));
    }
    for j in 1..n {
        for i in 0..j {
            match uplo {
                Uplo::Lower => a[(i, j)] = a[(j, i)],
                Uplo::Upper => a[(j, i)] = a[(i, j)],
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests_ma02ed {
    use super::*;
    use faer::Mat;

    #[test]
    fn symmetrize() {
        let a = Mat::from_fn(3, 3, |i, j| (10 * i + j) as f64);
        let mut b = a.clone();
        ma02ed(Uplo::Lower, b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 3, |i, j| a[(i.max(j), i.min(j))]));
        let mut b = a.clone();
        ma02ed(Uplo::Upper, b.as_mut()).unwrap();
        assert_eq!(b, Mat::from_fn(3, 3, |i, j| a[(i.min(j), i.max(j))]));
    }
}

/// MA02FD: modified hyperbolic plane rotation `(c, s)`, `c^2 + s^2 = 1`, with
/// `y1 = x1/c - (s/c)*x2 = sqrt(x1^2 - x2^2)` and `-s*y1 + c*x2 = 0`.
/// `x1` is overwritten by `y1`. Fails (INFO = 1) when `|x2| >= |x1|`
/// and not both are zero (SSS-MA02FD).
pub fn ma02fd(x1: &mut f64, x2: f64) -> Result<(f64, f64)> {
    if (*x1 != 0.0 || x2 != 0.0) && x2.abs() >= x1.abs() {
        return Err(Error::Computation { info: 1, reason: "|x2| >= |x1|" });
    }
    if *x1 == 0.0 {
        return Ok((1.0, 0.0));
    }
    let s = x2 / *x1;
    let c = ((1.0 - s).sqrt() * (1.0 + s).sqrt()).copysign(*x1);
    *x1 *= c;
    Ok((c, s))
}

#[cfg(test)]
mod tests_ma02fd {
    use super::*;

    #[test]
    fn rotation() {
        let mut x1 = 5.0;
        let (c, s) = ma02fd(&mut x1, 3.0).unwrap();
        assert!((s - 0.6).abs() < 1e-15 && (c - 0.8).abs() < 1e-15);
        assert!((x1 - 4.0).abs() < 1e-15);
        let mut x1 = -5.0;
        let (c, _) = ma02fd(&mut x1, 3.0).unwrap();
        assert!(c < 0.0 && (x1 - 4.0).abs() < 1e-15);
        let mut x1 = 0.0;
        assert_eq!(ma02fd(&mut x1, 0.0).unwrap(), (1.0, 0.0));
        assert!(ma02fd(&mut 2.0, 2.0).is_err());
    }
}

/// MA02GD: column interchanges on `a`: for each column `j` in `k1..=k2`
/// (reverse order when `incx < 0`), swap columns `j` and `ipiv[jx]`, as after
/// LAPACK DGETRF. Indices in `ipiv` are 0-based. `incx == 0` does nothing (SSS-MA02GD).
pub fn ma02gd(
    mut a: MatMut<'_, f64>,
    k1: usize,
    k2: usize,
    ipiv: &[usize],
    incx: isize,
) -> Result<()> {
    if incx == 0 || a.nrows() == 0 || k1 > k2 {
        return Ok(());
    }
    let ncols = a.ncols();
    let step = incx.unsigned_abs();
    let mut swap = |j: usize, jx: usize| -> Result<()> {
        let jp = *ipiv.get(jx).ok_or(Error::IllegalArgument("IPIV"))?;
        if j >= ncols || jp >= ncols {
            return Err(Error::IllegalArgument("IPIV"));
        }
        // Reference: plans/20261219_184953_simd-vectorization.md
        faer::perm::swap_cols_idx(a.as_mut(), j, jp);
        Ok(())
    };
    if incx > 0 {
        for (n, j) in (k1..=k2).enumerate() {
            swap(j, k1 + n * step)?;
        }
    } else {
        for (n, j) in (k1..=k2).rev().enumerate() {
            swap(j, (k2 - n) * step)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests_ma02gd {
    use super::*;
    use faer::Mat;

    #[test]
    fn interchanges() {
        let a = Mat::from_fn(2, 3, |i, j| (10 * i + j) as f64);
        // Forward: swap 0<->2, then 1<->2.
        let mut b = a.clone();
        ma02gd(b.as_mut(), 0, 1, &[2, 2], 1).unwrap();
        let cols = [2, 0, 1];
        assert_eq!(b, Mat::from_fn(2, 3, |i, j| a[(i, cols[j])]));
        // Reverse undoes forward.
        ma02gd(b.as_mut(), 0, 1, &[2, 2], -1).unwrap();
        assert_eq!(b, a);
        // Stride 2 reads ipiv[0] and ipiv[2].
        let mut b = a.clone();
        ma02gd(b.as_mut(), 0, 1, &[1, 9, 1], 2).unwrap();
        assert_eq!(b, Mat::from_fn(2, 3, |i, j| a[(i, [1, 0, 2][j])]));
        assert!(ma02gd(b.as_mut(), 0, 0, &[5], 1).is_err());
    }
}

/// MA02HD: true if `a` equals `diag * I` restricted to `job`: upper
/// trapezoid (`Upper`), lower trapezoid (`Lower`) or whole matrix (`Full`).
/// Entries outside the selected part are ignored (SSS-MA02HD).
pub fn ma02hd(job: Part, diag: f64, a: MatRef<'_, f64>) -> bool {
    // Reference: plans/20261219_184953_simd-vectorization.md
    let (m, n) = (a.nrows(), a.ncols());
    for j in 0..n {
        // Rows of column j that the job covers, as the range lo..hi.
        let (lo, hi) = match job {
            Part::Upper => (0, (j + 1).min(m)),
            Part::Lower => (j.min(m), m),
            Part::Full => (0, m),
        };
        let col = crate::la::simd::mat_col(a, j);
        let col = &col[lo..hi];
        let mut bad = false;
        if j >= lo && j < hi {
            bad = col[j - lo] != diag;
            // Off-diagonal parts on either side of the diagonal entry.
            bad |= !all_zero(&col[..j - lo]) | !all_zero(&col[j - lo + 1..]);
        } else {
            bad |= !all_zero(col);
        }
        if bad {
            return false;
        }
    }
    true
}

/// True when every entry is `0.0`; branch-free per chunk so it vectorizes.
fn all_zero(x: &[f64]) -> bool {
    let mut chunks = x.chunks_exact(8);
    for c in &mut chunks {
        let mut bad = false;
        for &v in c {
            bad |= v != 0.0;
        }
        if bad {
            return false;
        }
    }
    chunks.remainder().iter().all(|&v| v == 0.0)
}

#[cfg(test)]
mod tests_ma02hd {
    use super::*;
    use faer::Mat;

    #[test]
    fn diagonal_check() {
        let mut a = Mat::from_fn(3, 4, |i, j| if i == j { 2.0 } else { 0.0 });
        assert!(ma02hd(Part::Full, 2.0, a.as_ref()));
        assert!(!ma02hd(Part::Full, 1.0, a.as_ref()));
        a[(2, 0)] = 7.0;
        assert!(ma02hd(Part::Upper, 2.0, a.as_ref()));
        assert!(!ma02hd(Part::Lower, 2.0, a.as_ref()));
        a[(0, 3)] = 7.0;
        assert!(!ma02hd(Part::Upper, 2.0, a.as_ref()));
        a[(2, 0)] = 0.0;
        assert!(ma02hd(Part::Lower, 2.0, a.as_ref()));
    }
}
