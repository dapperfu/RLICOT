//! BB03AD: CTLEX benchmark examples of continuous-time Lyapunov equations (SSS-BB03AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::Mat;

/// Kind of parameter values used by the benchmark generators (Fortran DEF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchDef {
    /// `'D'`: default values are used and written back to `dpar`/`ipar`.
    Default,
    /// `'N'`: the values in `dpar`/`ipar` are used.
    NonDefault,
}

/// Generated Lyapunov benchmark: `A' X E + E' X A = Y` (continuous) or
/// `A' X A - E' X E = Y` (discrete), with `Y = -B' B` and `X = U' U` when given.
#[derive(Debug, Clone)]
pub struct LyapBenchmark {
    /// Availability flags (Fortran VEC): N, M, E not identity, A, Y, B, X, U.
    pub vec: [bool; 8],
    /// Order of E and A.
    pub n: usize,
    /// Rows of B (0 when B is not provided).
    pub m: usize,
    /// N-by-N matrix E (identity when `vec[2]` is false).
    pub e: Mat<f64>,
    /// N-by-N matrix A.
    pub a: Mat<f64>,
    /// N-by-N right hand side Y.
    pub y: Mat<f64>,
    /// M-by-N matrix B (meaningful only when `vec[5]`).
    pub b: Mat<f64>,
    /// N-by-N solution X (meaningful only when `vec[6]`; zero otherwise).
    pub x: Mat<f64>,
    /// N-by-N Cholesky factor U (meaningful only when `vec[7]`; zero otherwise).
    pub u: Mat<f64>,
    /// Short description of the example.
    pub note: &'static str,
}

/// `M <- H M H` with `H = I - (2/n) w w'` (left then right, as DGEMV/DGER in the Fortran).
pub(crate) fn reflect_both(m: &mut Mat<f64>, w: &[f64]) {
    let n = w.len();
    let s = 2.0 / n as f64;
    let t: Vec<f64> = (0..n).map(|j| (0..n).map(|i| m[(i, j)] * w[i]).sum()).collect();
    for j in 0..n {
        for i in 0..n {
            m[(i, j)] -= s * w[i] * t[j];
        }
    }
    let t: Vec<f64> = (0..n).map(|i| (0..n).map(|j| m[(i, j)] * w[j]).sum()).collect();
    for j in 0..n {
        for i in 0..n {
            m[(i, j)] -= s * t[i] * w[j];
        }
    }
}

/// `b <- b H` for a row vector `b`.
pub(crate) fn reflect_row(b: &mut Mat<f64>, w: &[f64]) {
    let n = w.len();
    let s = 2.0 / n as f64;
    let d: f64 = (0..n).map(|j| b[(0, j)] * w[j]).sum();
    for j in 0..n {
        b[(0, j)] -= s * d * w[j];
    }
}

/// `y <- y - b' b` for a 1-by-N `b`.
pub(crate) fn minus_btb(y: &mut Mat<f64>, b: &Mat<f64>) {
    let n = y.nrows();
    for j in 0..n {
        for i in 0..n {
            y[(i, j)] -= b[(0, i)] * b[(0, j)];
        }
    }
}

/// Alternating sign vector `1 - 2 mod(j,2)` for j = 1..n.
pub(crate) fn alt(n: usize) -> Vec<f64> {
    (1..=n).map(|j| if j % 2 == 1 { -1.0 } else { 1.0 }).collect()
}

/// Parameter check shared by the generators: IPAR errors take precedence
/// over DPAR errors, as in the Fortran (INFO = -4 is assigned after -3).
pub(crate) fn check(dpar_bad: bool, ipar_bad: bool) -> Result<()> {
    if ipar_bad {
        Err(Error::IllegalArgument("IPAR"))
    } else if dpar_bad {
        Err(Error::IllegalArgument("DPAR"))
    } else {
        Ok(())
    }
}

/// BB03AD: generate CTLEX example `nr = [nr1, nr2]` (only group 4 exists).
/// For `BenchDef::Default` the defaults are written to `dpar` and `ipar`.
///
/// Purpose: Pure Rust port of the SLICOT CTLEX benchmark generator.
/// Rationale: Outputs are returned as owned matrices, so no leading dimensions or workspace are passed.
/// Reference: Req: SSS-BB03AD, plans/20261218_173616_complete-slicot-port.md
pub fn bb03ad(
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
            let dbad = if ex1 { dpar[0] <= 1.0 } else { dpar[0] >= 0.0 } || dpar[1] <= 1.0;
            check(dbad, ipar[0] < 2)?;
            let n = ipar[0] as usize;
            vec[5] = true;
            vec[6] = ex1;
            let e = Mat::<f64>::identity(n, n);
            let mut a = Mat::<f64>::zeros(n, n);
            let mut x = Mat::<f64>::zeros(n, n);
            let mut b = Mat::<f64>::zeros(1, n);
            let twobyn = 2.0 / n as f64;
            if ex1 {
                for j in 0..n {
                    let temp = dpar[0].powi(j as i32);
                    a[(j, j)] = -temp;
                    for i in 0..n {
                        x[(i, j)] = ((i + 1) * (j + 1)) as f64 / (temp + dpar[0].powi(i as i32));
                    }
                }
            } else {
                for j in 0..n {
                    a[(j, j)] = dpar[0];
                    b[(0, j)] = -twobyn;
                    if j + 1 < n {
                        a[(j, j + 1)] = 1.0;
                    }
                }
                b[(0, 0)] = 1.0 - twobyn;
            }
            let ones = vec![1.0; n];
            reflect_both(&mut a, &ones);
            if ex1 {
                reflect_both(&mut x, &ones);
            }
            let s = dpar[1];
            for j in 0..n {
                b[(0, j)] = if ex1 {
                    (j as f64 - n as f64) / s.powi(j as i32)
                } else {
                    b[(0, j)] / s.powi(j as i32)
                };
                for i in 0..n {
                    if ex1 {
                        x[(i, j)] /= s.powi((i + j) as i32);
                    }
                    a[(i, j)] *= s.powi(i as i32 - j as i32);
                }
            }
            let w = alt(n);
            reflect_both(&mut a, &w);
            if ex1 {
                reflect_both(&mut x, &w);
            }
            reflect_row(&mut b, &w);
            let mut y = Mat::<f64>::zeros(n, n);
            minus_btb(&mut y, &b);
            let note = if ex1 { "CTLEX: Example 4.1" } else { "CTLEX: Example 4.2" };
            Ok(LyapBenchmark { vec, n, m: 1, e, a, y, b, x, u: Mat::zeros(n, n), note })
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
            let a = Mat::from_fn(n, n, |i, j| if i == j { i as f64 + t } else if i < j { 1.0 } else { 0.0 });
            let x = Mat::from_fn(n, n, |_, _| 1.0);
            let nf = n as f64;
            let y11 = 2.0 * t + 2.0 * (nf - 1.0) * t * t;
            let ttp1 = 2.0 * (nf + 1.0) * t + 2.0 - t * t;
            let ttm1 = 2.0 * (nf - 1.0) * t + 2.0 - t * t;
            let y = Mat::from_fn(n, n, |i, j| {
                let yi1 = y11 + i as f64 * ttm1;
                if j == 0 { yi1 } else { yi1 + j as f64 * (ttp1 - 4.0 * (i + 1) as f64 * t) }
            });
            Ok(LyapBenchmark {
                vec, n, m: 0, e, a, y, b: Mat::zeros(0, n), x, u: Mat::zeros(n, n),
                note: "CTLEX: Example 4.3",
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
                let temp = -dpar[0].powi(i as i32);
                fill_44_block(&mut a, n, i, temp, temp, temp);
            }
            Ok(finish_44(vec, n, a, "CTLEX: Example 4.4"))
        }
        _ => Err(Error::IllegalArgument("NR")),
    }
}

/// Block row `i` (1-based) of Example 4.4 before the cumulative row sums:
/// `t3` goes in row `n-3i+3`, `2*t2` in row `n-3i+2` (with `t2` in its last
/// column), and `t2` in row `n-3i+1`, column `3i`.
pub(crate) fn fill_44_block(a: &mut Mat<f64>, n: usize, i: usize, t3: f64, t2: f64, _t: f64) {
    // 1-based index helper mirroring the Fortran A(r,c).
    let mut set = |r: usize, c: usize, v: f64| a[(r - 1, c - 1)] = v;
    for j in 1..i {
        for k in 0..3 {
            set(n - i * 3 + 3, j * 3 - k, t3);
            set(n - i * 3 + 2, j * 3 - k, 2.0 * t2);
        }
    }
    set(n - i * 3 + 3, i * 3 - 2, t3);
    set(n - i * 3 + 2, i * 3 - 2, 2.0 * t2);
    set(n - i * 3 + 2, i * 3 - 1, 2.0 * t2);
    set(n - i * 3 + 2, i * 3, t2);
    set(n - i * 3 + 1, i * 3, t2);
}

/// Shared tail of Example 4.4 (CTLEX and DTLEX): cumulative row sums of A, then B, E, Y.
pub(crate) fn finish_44(vec: [bool; 8], n: usize, mut a: Mat<f64>, note: &'static str) -> LyapBenchmark {
    for j in 1..n {
        for c in 0..n {
            let v = a[(j - 1, c)];
            a[(j, c)] += v;
        }
    }
    let b = Mat::from_fn(1, n, |_, j| (j + 1) as f64);
    let e = Mat::from_fn(n, n, |i, c| ((i + 1).min(n - c)) as f64);
    let y = Mat::from_fn(n, n, |i, j| -(((i + 1) * (j + 1)) as f64));
    LyapBenchmark { vec, n, m: 1, e, a, y, b, x: Mat::zeros(n, n), u: Mat::zeros(n, n), note }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::matmul::matmul;
    use faer::{Accum, Par};

    fn residual(p: &LyapBenchmark) -> f64 {
        // A' X E + E' X A - Y
        let n = p.n;
        let mut xe = Mat::<f64>::zeros(n, n);
        matmul(xe.as_mut(), Accum::Replace, p.x.as_ref(), p.e.as_ref(), 1.0, Par::Seq);
        let mut r = Mat::<f64>::zeros(n, n);
        matmul(r.as_mut(), Accum::Replace, p.a.transpose(), xe.as_ref(), 1.0, Par::Seq);
        let mut res = 0.0f64;
        for j in 0..n {
            for i in 0..n {
                res = res.max((r[(i, j)] + r[(j, i)] - p.y[(i, j)]).abs());
            }
        }
        res
    }

    #[test]
    fn defaults_solve_equation() {
        for k in [1, 3] {
            let (mut d, mut i) = ([0.0; 2], [0]);
            let p = bb03ad(BenchDef::Default, [4, k], &mut d, &mut i).unwrap();
            assert_eq!(i[0], 10);
            let scale = p.y.norm_max().max(1.0);
            assert!(residual(&p) < 1e-8 * scale, "example {k}: {}", residual(&p));
        }
    }

    #[test]
    fn example_42_and_44_shapes() {
        let p = bb03ad(BenchDef::Default, [4, 2], &mut [0.0; 2], &mut [0]).unwrap();
        assert_eq!((p.n, p.m), (10, 1));
        let p = bb03ad(BenchDef::NonDefault, [4, 4], &mut [2.0, 0.0], &mut [2]).unwrap();
        assert_eq!((p.n, p.m), (6, 1));
        assert_eq!(p.e[(0, 5)], 1.0);
        assert_eq!(p.e[(5, 0)], 6.0);
        assert!(p.vec[2] && p.vec[5] && !p.vec[6]);
    }

    #[test]
    fn illegal_arguments() {
        let err = |def, nr, mut d: [f64; 2], mut i: [i32; 1]| bb03ad(def, nr, &mut d, &mut i).unwrap_err();
        assert_eq!(err(BenchDef::Default, [1, 1], [0.0; 2], [0]), Error::IllegalArgument("NR"));
        assert_eq!(err(BenchDef::Default, [4, 5], [0.0; 2], [0]), Error::IllegalArgument("NR"));
        assert_eq!(err(BenchDef::NonDefault, [4, 1], [1.0, 2.0], [5]), Error::IllegalArgument("DPAR"));
        assert_eq!(err(BenchDef::NonDefault, [4, 1], [1.0, 2.0], [1]), Error::IllegalArgument("IPAR"));
    }
}
