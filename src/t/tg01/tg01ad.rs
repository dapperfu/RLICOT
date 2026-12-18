//! TG01AD: balancing of the descriptor system pencil (A - lambda E, B, C) (SSS-TG01AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{MatMut, MatRef};

/// Which of B and C TG01AD takes into account (Fortran JOB = 'A', 'B', 'C', 'N').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalanceJob {
    /// Balance all of A, E, B and C.
    All,
    /// Balance A, E and B; C is not referenced.
    B,
    /// Balance A, E and C; B is not referenced.
    C,
    /// Balance A and E only; B and C are not referenced.
    None,
}

fn max_abs_row(a: MatRef<'_, f64>, i: usize) -> f64 {
    (0..a.ncols()).fold(0.0, |m: f64, j| m.max(a[(i, j)].abs()))
}

fn max_abs_col(a: MatRef<'_, f64>, j: usize) -> f64 {
    (0..a.nrows()).fold(0.0, |m: f64, i| m.max(a[(i, j)].abs()))
}

/// TG01AD: balance the L x N pencil `a - lambda e` together with `b`
/// (L x M) and `c` (P x N) by the diagonal scalings `Dl` and `Dr`
/// (powers of 10), overwriting `a <- Dl*a*Dr`, `e <- Dl*e*Dr`,
/// `b <- Dl*b`, `c <- c*Dr`. Entries of magnitude `<= thresh` are ignored
/// when computing the scalings. Returns `(lscale, rscale)`, the diagonals
/// of `Dl` (length L) and `Dr` (length N).
pub fn tg01ad(
    job: BalanceJob,
    thresh: f64,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (l, n) = (a.nrows(), a.ncols());
    let (m, p) = (b.ncols(), c.nrows());
    let mut withb = matches!(job, BalanceJob::All | BalanceJob::B);
    let mut withc = matches!(job, BalanceJob::All | BalanceJob::C);
    if !(thresh >= 0.0) {
        return Err(Error::IllegalArgument("THRESH"));
    }
    if e.nrows() != l || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if withb && m > 0 && b.nrows() != l {
        return Err(Error::IllegalArgument("B"));
    }
    if withc && p > 0 && c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if l == 0 || n == 0 {
        return Ok((vec![1.0; l], vec![1.0; n]));
    }
    if m == 0 {
        withb = false;
    }
    if p == 0 {
        withc = false;
    }
    let sclfac = 10.0f64;
    let basl = sclfac.log10();
    let lg = |t: f64| if t > thresh { t.log10() / basl } else { 0.0 };
    let mut lscale = vec![0.0; l];
    let mut rscale = vec![0.0; n];
    // Fortran DWORK blocks: rc = 1..N, lc = KW1, lw = KW2, rw = KW3, lb = KW4, rb = KW5.
    let mut rc = vec![0.0; n];
    let mut lc = vec![0.0; l];
    let mut lw = vec![0.0; l];
    let mut rw = vec![0.0; n];
    let mut lb = vec![0.0; l];
    let mut rb = vec![0.0; n];
    for i in 0..l {
        for j in 0..n {
            let s = lg(a[(i, j)].abs()) + lg(e[(i, j)].abs());
            lb[i] -= s;
            rb[j] -= s;
        }
    }
    if withb {
        for i in 0..l {
            let tb = max_abs_row(b.as_ref(), i);
            if tb > thresh {
                lb[i] -= tb.log10() / basl;
            }
        }
    }
    if withc {
        for j in 0..n {
            let tc = max_abs_col(c.as_ref(), j);
            if tc > thresh {
                rb[j] -= tc.log10() / basl;
            }
        }
    }
    let coef = 1.0 / (l + n) as f64;
    let coef2 = coef * coef;
    let coef5 = 0.5 * coef2;
    let nrp2 = l.max(n) + 2;
    let mut beta = 0.0;
    let mut pgamma = 0.0;
    let mut it = 1;
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f64>();
    loop {
        let mut gamma = dot(&lb, &lb) + dot(&rb, &rb);
        let ew: f64 = lb.iter().sum();
        let ewc: f64 = rb.iter().sum();
        gamma = coef * gamma - coef2 * (ew * ew + ewc * ewc) - coef5 * (ew - ewc).powi(2);
        if gamma == 0.0 {
            break;
        }
        if it != 1 {
            beta = gamma / pgamma;
        }
        let t = coef5 * (ewc - 3.0 * ew);
        let tc = coef5 * (ew - 3.0 * ewc);
        for i in 0..l {
            lc[i] = beta * lc[i] + coef * lb[i] + t;
        }
        for j in 0..n {
            rc[j] = beta * rc[j] + coef * rb[j] + tc;
        }
        for i in 0..l {
            let mut kount = 0usize;
            let mut sum = 0.0;
            for j in 0..n {
                if a[(i, j)].abs() > thresh {
                    kount += 1;
                    sum += rc[j];
                }
                if e[(i, j)].abs() > thresh {
                    kount += 1;
                    sum += rc[j];
                }
            }
            if withb && max_abs_row(b.as_ref(), i) > thresh {
                kount += 1;
            }
            lw[i] = kount as f64 * lc[i] + sum;
        }
        for j in 0..n {
            let mut kount = 0usize;
            let mut sum = 0.0;
            for i in 0..l {
                if a[(i, j)].abs() > thresh {
                    kount += 1;
                    sum += lc[i];
                }
                if e[(i, j)].abs() > thresh {
                    kount += 1;
                    sum += lc[i];
                }
            }
            if withc && max_abs_col(c.as_ref(), j) > thresh {
                kount += 1;
            }
            rw[j] = kount as f64 * rc[j] + sum;
        }
        let alpha = gamma / (dot(&lc, &lw) + dot(&rc, &rw));
        let mut cmax: f64 = 0.0;
        for i in 0..l {
            let cor = alpha * lc[i];
            cmax = cmax.max(cor.abs());
            lscale[i] += cor;
        }
        for j in 0..n {
            let cor = alpha * rc[j];
            cmax = cmax.max(cor.abs());
            rscale[j] += cor;
        }
        if cmax < 0.5 {
            break;
        }
        for i in 0..l {
            lb[i] -= alpha * lw[i];
        }
        for j in 0..n {
            rb[j] -= alpha * rw[j];
        }
        pgamma = gamma;
        it += 1;
        if it > nrp2 {
            break;
        }
    }
    let sfmin = f64::MIN_POSITIVE;
    let sfmax = 1.0 / sfmin;
    let lsfmin = (sfmin.log10() / basl + 1.0) as i32;
    let lsfmax = (sfmax.log10() / basl) as i32;
    let round = |x: f64| (x + 0.5f64.copysign(x)) as i32;
    for i in 0..l {
        let mut rab = max_abs_row(a.as_ref(), i).max(max_abs_row(e.as_ref(), i));
        if withb {
            rab = rab.max(max_abs_row(b.as_ref(), i));
        }
        let lrab = ((rab + sfmin).log10() / basl + 1.0) as i32;
        let ir = round(lscale[i]).max(lsfmin).min(lsfmax).min(lsfmax - lrab);
        lscale[i] = sclfac.powi(ir);
    }
    for j in 0..n {
        let mut cab = max_abs_col(a.as_ref(), j).max(max_abs_col(e.as_ref(), j));
        if withc {
            cab = cab.max(max_abs_col(c.as_ref(), j));
        }
        let lcab = ((cab + sfmin).log10() / basl + 1.0) as i32;
        let jc = round(rscale[j]).max(lsfmin).min(lsfmax).min(lsfmax - lcab);
        rscale[j] = sclfac.powi(jc);
    }
    for i in 0..l {
        for j in 0..n {
            a[(i, j)] *= lscale[i];
            e[(i, j)] *= lscale[i];
        }
        if withb {
            for j in 0..m {
                b[(i, j)] *= lscale[i];
            }
        }
    }
    for j in 0..n {
        for i in 0..l {
            a[(i, j)] *= rscale[j];
            e[(i, j)] *= rscale[j];
        }
        if withc {
            for i in 0..p {
                c[(i, j)] *= rscale[j];
            }
        }
    }
    Ok((lscale, rscale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn scales_are_powers_of_ten_and_consistent() {
        let a0 = mat![[1.0, 1e4], [1e-4, 1.0]];
        let e0 = mat![[1.0, 0.0], [0.0, 1.0]];
        let (mut a, mut e) = (a0.clone(), e0.clone());
        let mut b = Mat::<f64>::zeros(2, 0);
        let mut c = Mat::<f64>::zeros(0, 2);
        let (ls, rs) = tg01ad(BalanceJob::None, 0.0, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((a[(i, j)] - ls[i] * a0[(i, j)] * rs[j]).abs() <= 1e-12 * a[(i, j)].abs().max(1.0));
            }
            assert!((ls[i].log10() - ls[i].log10().round()).abs() < 1e-12);
        }
        assert!(a[(0, 1)].abs() < 1e4);
    }

    #[test]
    fn rejects_bad_args() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut e = Mat::<f64>::zeros(2, 3);
        let mut b = Mat::<f64>::zeros(2, 0);
        let mut c = Mat::<f64>::zeros(0, 2);
        assert_eq!(
            tg01ad(BalanceJob::All, 0.0, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut()),
            Err(Error::IllegalArgument("E"))
        );
        let mut e = Mat::<f64>::zeros(2, 2);
        assert!(tg01ad(BalanceJob::All, -1.0, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut()).is_err());
    }
}
