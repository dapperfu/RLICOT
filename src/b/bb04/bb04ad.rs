//! BB04AD: DTLEX benchmark examples of discrete-time Lyapunov equations (SSS-BB04AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::b::bb03::{alt, check, fill_44_block, finish_44, minus_btb, reflect_both, reflect_row};
use crate::b::bb03::{BenchDef, LyapBenchmark};
use crate::error::{Error, Result};
use faer::Mat;

/// BB04AD: generate DTLEX example `nr = [nr1, nr2]` of `A' X A - E' X E = Y`
/// (only group 4 exists). For `BenchDef::Default` the defaults are written to
/// `dpar` and `ipar`.
///
/// Purpose: Pure Rust port of the SLICOT DTLEX benchmark generator.
/// Rationale: Outputs are returned as owned matrices, so no leading dimensions or workspace are passed.
/// Reference: Req: SSS-BB04AD, plans/20261218_173616_complete-slicot-port.md
pub fn bb04ad(
    def: BenchDef,
    nr: [i32; 2],
    dpar: &mut [f64; 2],
    ipar: &mut [i32; 1],
) -> Result<LyapBenchmark> {
    if nr[0] != 4 {
        return Err(Error::IllegalArgument("NR"));
    }
    let dflt = def == BenchDef::Default;
    let mut vec = [true, true, false, true, true, false, false, false];
    match nr[1] {
        1 | 2 => {
            let ex1 = nr[1] == 1;
            if dflt {
                ipar[0] = 10;
                *dpar = if ex1 { [1.5, 1.5] } else { [-0.5, 1.5] };
            }
            let dbad = if ex1 { dpar[0] <= 1.0 } else { dpar[0] <= -1.0 || dpar[0] >= 1.0 }
                || dpar[1] <= 1.0;
            check(dbad, ipar[0] < 2)?;
            let n = ipar[0] as usize;
            vec[5] = true;
            vec[6] = ex1;
            let twobyn = 2.0 / n as f64;
            let mut a = Mat::<f64>::zeros(n, n);
            let mut b = Mat::from_fn(1, n, |_, j| if j == 0 { 1.0 - twobyn } else { -twobyn });
            for i in 0..n {
                if ex1 {
                    let t = dpar[0].powi(i as i32);
                    a[(i, i)] = (t - 1.0) / (t + 1.0);
                } else {
                    a[(i, i)] = dpar[0];
                    if i + 1 < n {
                        a[(i, i + 1)] = 1.0;
                    }
                }
            }
            reflect_both(&mut a, &vec![1.0; n]);
            let s = dpar[1];
            for j in 0..n {
                b[(0, j)] /= s.powi(j as i32);
                for i in 0..n {
                    a[(i, j)] *= s.powi(i as i32 - j as i32);
                }
            }
            let w = alt(n);
            reflect_both(&mut a, &w);
            reflect_row(&mut b, &w);
            let mut y = Mat::<f64>::zeros(n, n);
            minus_btb(&mut y, &b);
            let x = if ex1 { Mat::from_fn(n, n, |i, j| -y[(i, j)]) } else { Mat::zeros(n, n) };
            let note = if ex1 { "DTLEX: Example 4.1" } else { "DTLEX: Example 4.2" };
            Ok(LyapBenchmark { vec, n, m: 1, e: Mat::identity(n, n), a, y, b, x, u: Mat::zeros(n, n), note })
        }
        3 => {
            if dflt {
                ipar[0] = 10;
                dpar[0] = 10.0;
            }
            check(dpar[0] < 0.0, ipar[0] < 2)?;
            let n = ipar[0] as usize;
            vec[2] = true;
            vec[6] = true;
            let t = 2f64.powf(-dpar[0]);
            let e = Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else if i > j { t } else { 0.0 });
            let a = Mat::from_fn(n, n, |i, j| if i == j { (i + 1) as f64 + t } else if i < j { 1.0 } else { 0.0 });
            let nn = n as i64;
            let y = Mat::from_fn(n, n, |i, j| {
                let (i, j) = (i as i64 + 1, j as i64 + 1);
                t * t * (1 - (nn - i) * (nn - j)) as f64
                    + t * (3 * (i + j) - 2 * (nn + 1)) as f64
                    + 4.0 * (i * j) as f64
                    - 2.0 * (i + j) as f64
            });
            Ok(LyapBenchmark {
                vec, n, m: 0, e, a, y, b: Mat::zeros(0, n), x: Mat::from_fn(n, n, |_, _| 1.0),
                u: Mat::zeros(n, n), note: "DTLEX: Example 4.3",
            })
        }
        4 => {
            if dflt {
                ipar[0] = 10;
                dpar[0] = 1.5;
            }
            check(dpar[0] < 1.0, ipar[0] < 1)?;
            let q = ipar[0] as usize;
            let n = 3 * q;
            vec[2] = true;
            vec[5] = true;
            let mut a = Mat::<f64>::zeros(n, n);
            for i in 1..=q {
                let ttemp = 1.0 - 1.0 / dpar[0].powi(i as i32);
                let temp = -ttemp / 2f64.sqrt();
                fill_44_block(&mut a, n, i, ttemp, temp, temp);
            }
            Ok(finish_44(vec, n, a, "DTLEX: Example 4.4"))
        }
        _ => Err(Error::IllegalArgument("NR")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::matmul::matmul;
    use faer::{Accum, Par};

    fn quad(l: &Mat<f64>, x: &Mat<f64>) -> Mat<f64> {
        let n = l.nrows();
        let mut t = Mat::<f64>::zeros(n, n);
        matmul(t.as_mut(), Accum::Replace, x.as_ref(), l.as_ref(), 1.0, Par::Seq);
        let mut r = Mat::<f64>::zeros(n, n);
        matmul(r.as_mut(), Accum::Replace, l.transpose(), t.as_ref(), 1.0, Par::Seq);
        r
    }

    #[test]
    fn defaults_solve_equation() {
        for k in [1, 3] {
            let p = bb04ad(BenchDef::Default, [4, k], &mut [0.0; 2], &mut [0]).unwrap();
            let r = quad(&p.a, &p.x) - quad(&p.e, &p.x) - &p.y;
            assert!(r.norm_max() < 1e-8 * p.y.norm_max().max(1.0), "example {k}");
        }
    }

    #[test]
    fn illegal_arguments() {
        let err = |nr, mut d: [f64; 2], mut i: [i32; 1]| bb04ad(BenchDef::NonDefault, nr, &mut d, &mut i).unwrap_err();
        assert_eq!(err([3, 1], [0.0; 2], [0]), Error::IllegalArgument("NR"));
        assert_eq!(err([4, 2], [-1.0, 2.0], [5]), Error::IllegalArgument("DPAR"));
        assert_eq!(err([4, 4], [2.0, 0.0], [0]), Error::IllegalArgument("IPAR"));
        assert!(bb04ad(BenchDef::Default, [4, 4], &mut [0.0; 2], &mut [0]).is_ok());
    }
}
