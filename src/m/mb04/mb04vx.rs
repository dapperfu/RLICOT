//! MB04VX: separate the pencils s*E(eps)-A(eps) and s*E(inf)-A(inf) in
//! s*E(eps,inf)-A(eps,inf) (Algorithm 3.3.3 of Beelen) (SSS-MB04VX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::drotg::drotg;
use faer::MatMut;

/// MB04TU on columns `c1` (x) and `c2` (y), 1-based, over rows `1..=nr`.
fn tu_cols(a: &mut MatMut<'_, f64>, nr: usize, c1: usize, c2: usize, c: f64, s: f64) {
    for i in 0..nr {
        let (x, y) = (a[(i, c1 - 1)], a[(i, c2 - 1)]);
        a[(i, c1 - 1)] = c * y - s * x;
        a[(i, c2 - 1)] = c * x + s * y;
    }
}

/// MB04TU on rows `r1` (x) and `r2` (y), 1-based, over `nc` columns from `c0` (1-based).
fn tu_rows(a: &mut MatMut<'_, f64>, nc: usize, r1: usize, r2: usize, c0: usize, c: f64, s: f64) {
    for j in c0 - 1..c0 - 1 + nc {
        let (x, y) = (a[(r1 - 1, j)], a[(r2 - 1, j)]);
        a[(r1 - 1, j)] = c * y - s * x;
        a[(r2 - 1, j)] = c * x + s * y;
    }
}

/// DROTG on two matrix entries (1-based), writing back `r` and `z`.
fn rotg(a: &mut MatMut<'_, f64>, i1: usize, j1: usize, i2: usize, j2: usize) -> (f64, f64) {
    let (mut x, mut y) = (a[(i1 - 1, j1 - 1)], a[(i2 - 1, j2 - 1)]);
    let r = drotg(&mut x, &mut y);
    a[(i1 - 1, j1 - 1)] = x;
    a[(i2 - 1, j2 - 1)] = y;
    (r.c, r.s)
}

/// MB04VX: given `a`, `e` (m x n) after Algorithms 3.2.1 and 3.3.1 (staircase
/// form with triangularized full rank blocks, see MB04TY), reduce each
/// `E(k,k+1)` to square form, moving rows/columns into `s*E(inf)-A(inf)`.
/// `inuk`, `imuk` (length NBLCKS) hold the block dimensions of
/// `s*E(eps,inf)-A(eps,inf)` on entry and of `s*E(eps)-A(eps)` on exit.
/// Row rotations update the m x m `q` and column rotations the n x n `z` when
/// given (`None`: not referenced).
/// Returns `[meps, neps, minf]` (Fortran MNEI).
/// Reference: Req: SSS-MB04VX, plans/20261218_173616_complete-slicot-port.md
pub fn mb04vx(
    inuk: &mut [usize],
    imuk: &mut [usize],
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut q: Option<MatMut<'_, f64>>,
    mut z: Option<MatMut<'_, f64>>,
) -> Result<[usize; 3]> {
    let (m, n) = (a.nrows(), a.ncols());
    if e.nrows() != m || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if inuk.len() != imuk.len() {
        return Err(Error::IllegalArgument("IMUK"));
    }
    if q.as_ref().is_some_and(|q| q.nrows() != m || q.ncols() != m) {
        return Err(Error::IllegalArgument("Q"));
    }
    if z.as_ref().is_some_and(|z| z.nrows() != n || z.ncols() != n) {
        return Err(Error::IllegalArgument("Z"));
    }
    if m == 0 || n == 0 {
        return Ok([0, 0, 0]);
    }
    let nblcks = inuk.len();
    let mut ismuk: usize = imuk.iter().sum();
    let mut isnuk: usize = inuk.iter().sum();
    let (mut meps, mut neps, mut minf) = (isnuk, ismuk, 0);
    let mut mukp1 = 0;
    // 1-based indices as in the Fortran below.
    for k in (1..=nblcks).rev() {
        let mut nuk = inuk[k - 1];
        let mut muk = imuk[k - 1];
        while nuk > mukp1 {
            let (mut sk1p1, mut tk1p1) = (0, 0);
            for ip in k + 1..=nblcks {
                let tp1 = ismuk + tk1p1;
                let ra = isnuk + sk1p1;
                let ca = tp1;
                let mup = imuk[ip - 1];
                let nup = inuk[ip - 1];
                let mup1 = nup;
                for cja in ca..ca + mup - nup {
                    let (sc, ss) = rotg(&mut a, ra, cja, ra, cja + 1);
                    tu_cols(&mut a, ra - 1, cja, cja + 1, sc, ss);
                    a[(ra - 1, cja)] = a[(ra - 1, cja - 1)];
                    a[(ra - 1, cja - 1)] = 0.0;
                    tu_cols(&mut e, ra, cja, cja + 1, sc, ss);
                    if let Some(z) = z.as_mut() {
                        tu_cols(z, n, cja, cja + 1, sc, ss);
                    }
                }
                let mut cje = tp1 + mup;
                let mut cja = cje - mup1 - 1;
                for rje in ra + 1..=ra + mup1 {
                    cje += 1;
                    cja += 1;
                    let (sc, ss) = rotg(&mut e, rje, cje, rje - 1, cje);
                    tu_rows(&mut e, n - cje, rje, rje - 1, cje + 1, sc, ss);
                    e[(rje - 2, cje - 1)] = e[(rje - 1, cje - 1)];
                    e[(rje - 1, cje - 1)] = 0.0;
                    tu_rows(&mut a, n - cja + 1, rje, rje - 1, cja, sc, ss);
                    if let Some(q) = q.as_mut() {
                        tu_cols(q, m, rje, rje - 1, sc, ss);
                    }
                    let (sc, ss) = rotg(&mut a, rje, cja, rje, cja + 1);
                    tu_cols(&mut a, rje - 1, cja, cja + 1, sc, ss);
                    a[(rje - 1, cja)] = a[(rje - 1, cja - 1)];
                    a[(rje - 1, cja - 1)] = 0.0;
                    tu_cols(&mut e, rje, cja, cja + 1, sc, ss);
                    if let Some(z) = z.as_mut() {
                        tu_cols(z, n, cja, cja + 1, sc, ss);
                    }
                }
                sk1p1 += nup;
                tk1p1 += mup;
            }
            muk -= 1;
            nuk -= 1;
            ismuk -= 1;
            isnuk -= 1;
            meps -= 1;
            neps -= 1;
            minf += 1;
        }
        imuk[k - 1] = muk;
        inuk[k - 1] = nuk;
        isnuk -= nuk;
        ismuk -= muk;
        mukp1 = muk;
    }
    Ok([meps, neps, minf])
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn single_block_moves_infinite_part() {
        // One block nu = 2, mu = 2 (mu(2) = 0): A is 2x2 upper triangular, so
        // the whole pencil is s*E(inf)-A(inf); nothing changes in A or E.
        let mut a = Mat::from_fn(2, 2, |i, j| if i <= j { (i + j + 1) as f64 } else { 0.0 });
        let a0 = a.clone();
        let mut e = Mat::<f64>::zeros(2, 2);
        let (mut inuk, mut imuk) = (vec![2], vec![2]);
        let mnei = mb04vx(&mut inuk, &mut imuk, a.as_mut(), e.as_mut(), None, None).unwrap();
        assert_eq!(mnei, [0, 0, 2]);
        assert_eq!((inuk[0], imuk[0]), (0, 0));
        assert_eq!(a, a0);
    }

    #[test]
    fn empty() {
        let mut a = Mat::<f64>::zeros(0, 3);
        let mut e = Mat::<f64>::zeros(0, 3);
        assert_eq!(mb04vx(&mut [], &mut [], a.as_mut(), e.as_mut(), None, None).unwrap(), [0, 0, 0]);
    }
}
