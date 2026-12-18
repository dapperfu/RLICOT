//! BB02AD: DAREX benchmark examples for discrete-time algebraic Riccati equations (SSS-BB02AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::ma02::{ma02dd_pack, ma02dd_unpack, ma02ed};
use crate::types::Uplo;
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::DenseSolveCore;
use faer::{Accum, Mat, Par, Side};
use std::path::Path;

/// DEF: whether the default parameters of the example are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bb02Def {
    /// `'D'`: DPAR and IPAR(1) are overwritten with the defaults.
    Default,
    /// `'N'`: the given DPAR and IPAR(1) are used.
    NoDefault,
}

/// A symmetric matrix returned in full or packed storage (BPAR(2..3), BPAR(5..6)).
#[derive(Debug, Clone, PartialEq)]
pub enum SymStore {
    /// Conventional N-by-N storage (both triangles set).
    Full(Mat<f64>),
    /// Upper packed: entry (i,j), i <= j, at `i + j*(j+1)/2` (0-based).
    PackedUpper(Vec<f64>),
    /// Lower packed: entry (i,j), j <= i, at `i + (2n-j-1)*j/2` (0-based).
    PackedLower(Vec<f64>),
}

/// Data of one DAREX example.
#[derive(Debug, Clone)]
pub struct Bb02adOutput {
    /// CHPAR: short description of the example.
    pub chpar: String,
    /// VEC: availability flags of N, M, P, A, B, C, Q, R, S, X.
    pub vec: [bool; 10],
    pub n: usize,
    pub m: usize,
    pub p: usize,
    /// N-by-N matrix A.
    pub a: Mat<f64>,
    /// N-by-M matrix B (meaningful when `vec[4]`).
    pub b: Mat<f64>,
    /// P-by-N matrix C (meaningful when `vec[5]`).
    pub c: Mat<f64>,
    /// Q (BPAR(1)) or Q0 (otherwise), in the storage of BPAR(2..3).
    pub q: SymStore,
    /// G (BPAR(4)) or R (otherwise), in the storage of BPAR(5..6).
    pub r: SymStore,
    /// N-by-M matrix S when BPAR(7).
    pub s: Option<Mat<f64>>,
    /// Exact solution X when available.
    pub x: Option<Mat<f64>>,
}

const NEX: [usize; 4] = [13, 5, 0, 1];
const NDEF1: [usize; 13] = [2, 2, 2, 3, 4, 4, 4, 5, 6, 9, 11, 13, 26];
const NDEF2: [usize; 5] = [2, 2, 2, 3, 4];
const MDEF1: [usize; 13] = [1, 2, 1, 2, 2, 2, 4, 2, 2, 3, 2, 2, 6];
const MDEF2: [usize; 5] = [1, 2, 1, 3, 1];
const PDEF1: [usize; 13] = [1, 2, 2, 3, 4, 4, 4, 5, 2, 2, 4, 4, 12];
const PDEF2: [usize; 5] = [2, 2, 2, 3, 1];
const NOTES1: [&str; 13] = [
    "Van Dooren 1981, Ex. II: singular R matrix",
    "Ionescu/Weiss 1992: singular R matrix, nonzero S matrix",
    "Jonckheere 1981: (A,B) controllable, no solution X <= 0",
    "Sun 1998: R singular, Q non-definite",
    "Ackerson/Fu 1970 : satellite control problem",
    "Litkouhi 1983 : system with slow and fast modes",
    "Lu/Lin 1993, Ex. 4.3",
    "Gajic/Shen 1993, Section 2.7.4: chemical plant",
    "Davison/Wang 1974: nonzero S matrix",
    "Patnaik et al. 1980: tubular ammonia reactor",
    "Sima 1996, Sec. 1.2.2: paper machine model error integrators",
    "Sima 1996, Ex. 2.6: paper machine model with with disturbances",
    "Power plant model, Katayama et al., 1985",
];
const NOTES2: [&str; 5] = [
    "Laub 1979, Ex. 2: uncontrollable-unobservable data",
    "Laub 1979, Ex. 3: increasingly ill-conditioned R-matrix",
    "increasingly bad scaled system as eps -> oo",
    "Petkov et. al. 1989 : increasingly bad scaling as eps -> oo",
    "Pappas et al. 1980: process control of paper machine",
];
const NOTES4: &str = "Pappas et al. 1980, Ex. 3";

/// Fortran list-directed reader: each `read` starts at a new record and
/// discards the rest of the last record it touches.
struct ListReader<'a> {
    lines: std::str::Lines<'a>,
}

impl ListReader<'_> {
    fn read(&mut self, count: usize) -> Option<Vec<f64>> {
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let line = self.lines.next()?;
            for tok in line.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty()) {
                if out.len() == count {
                    break;
                }
                out.push(tok.replace(['D', 'd'], "E").parse().ok()?);
            }
        }
        Some(out)
    }
}

/// Packed-lower index (1-based `k`) of a `dim`-order matrix to (row, col), 0-based.
fn pl(dim: usize, k: usize) -> (usize, usize) {
    let mut k = k - 1;
    for j in 0..dim {
        let len = dim - j;
        if k < len {
            return (j + k, j);
        }
        k -= len;
    }
    unreachable!("packed index out of range")
}

/// Set packed-lower entry `k` (1-based) of the symmetric matrix `z`.
fn setp(z: &mut Mat<f64>, k: usize, v: f64) {
    let (i, j) = pl(z.nrows(), k);
    z[(i, j)] = v;
    z[(j, i)] = v;
}

fn store(z: Mat<f64>, full: bool, upper: bool) -> SymStore {
    let d = z.nrows();
    if full {
        return SymStore::Full(z);
    }
    let mut v = vec![0.0; d * (d + 1) / 2];
    let uplo = if upper { Uplo::Upper } else { Uplo::Lower };
    ma02dd_pack(uplo, z.as_ref(), &mut v).expect("sizes match");
    if upper { SymStore::PackedUpper(v) } else { SymStore::PackedLower(v) }
}

impl SymStore {
    /// Expand to a full symmetric matrix of order `dim`.
    pub fn to_full(&self, dim: usize) -> Mat<f64> {
        let (uplo, ap) = match self {
            SymStore::Full(z) => return z.clone(),
            SymStore::PackedUpper(v) => (Uplo::Upper, v),
            SymStore::PackedLower(v) => (Uplo::Lower, v),
        };
        let mut z = Mat::zeros(dim, dim);
        ma02dd_unpack(uplo, ap, z.as_mut()).expect("sizes match");
        ma02ed(uplo, z.as_mut()).expect("square");
        z
    }
}

fn file_error() -> Error {
    Error::Computation { info: 1, reason: "data file could not be opened or had wrong format" }
}

fn div_zero() -> Error {
    Error::Computation { info: 2, reason: "division by zero" }
}

/// `z <- v * z * v` for symmetric `v`.
fn congruence(v: &Mat<f64>, z: &mut Mat<f64>) {
    let n = v.nrows();
    let mut t = Mat::<f64>::zeros(n, n);
    matmul(t.as_mut(), Accum::Replace, v.as_ref(), z.as_ref(), 1.0, Par::Seq);
    matmul(z.as_mut(), Accum::Replace, t.as_ref(), v.as_ref(), 1.0, Par::Seq);
}

/// BB02AD: generate example `nr = (group, number)` of the DAREX collection.
///
/// `dpar` (4 entries) and `ipar` (N, M, P) are updated as in the Fortran.
/// `bpar` selects the output form exactly as the Fortran BPAR(1..7).
/// Examples 1.5-1.8, 1.10, 1.11 and 1.13 read `BB02<g><nn>.dat` from
/// `data_dir`. Errors: INFO = 1 (data file), 2 (division by zero),
/// 3 (singular R when G is requested).
///
/// Purpose: Provide the DAREX benchmark data for testing DARE solvers.
/// Rationale: Matrices are built in full form, then packed only on output, which keeps one code path per example.
/// Reference: Req: SSS-BB02AD, plans/20261218_173616_complete-slicot-port.md
pub fn bb02ad(
    def: Bb02Def,
    nr: (usize, usize),
    dpar: &mut [f64; 4],
    ipar: &mut [usize; 3],
    bpar: &[bool; 7],
    data_dir: &Path,
) -> Result<Bb02adOutput> {
    let (g, e) = nr;
    if !(1..=4).contains(&g) || e < 1 || e > NEX[g - 1] {
        return Err(Error::IllegalArgument("NR"));
    }
    let dflt = def == Bb02Def::Default;
    if g >= 3 {
        if dflt {
            ipar[0] = 100;
        }
        ipar[1] = 1;
        ipar[2] = ipar[0];
    } else if g == 1 {
        *ipar = [NDEF1[e - 1], MDEF1[e - 1], PDEF1[e - 1]];
    } else {
        *ipar = [NDEF2[e - 1], MDEF2[e - 1], PDEF2[e - 1]];
    }
    if ipar[0] < 1 {
        return Err(Error::IllegalArgument("IPAR"));
    }
    let (n, m, p) = (ipar[0], ipar[1], ipar[2]);
    let has_x = (g == 1 && matches!(e, 1 | 3 | 4)) || (g == 2 && (e == 1 || e >= 3)) || g == 4;

    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, m);
    let mut c = Mat::<f64>::zeros(p, n);
    let mut q0 = Mat::<f64>::zeros(p, p);
    let mut r = Mat::<f64>::zeros(m, m);
    let mut s = Mat::<f64>::zeros(n, m);
    let mut x = Mat::<f64>::zeros(n, n);
    // IDENT: B, C, Q0, R is the identity.
    let ident: [u8; 4];

    if g == 1 {
        match e {
            1 => {
                a[(0, 0)] = 2.0;
                a[(1, 0)] = 1.0;
                a[(0, 1)] = -1.0;
                b[(0, 0)] = 1.0;
                q0[(0, 0)] = 1.0;
                c[(0, 1)] = 1.0;
                x = Mat::identity(n, n);
                ident = *b"0000";
            }
            2 => {
                a[(0, 1)] = 1.0;
                a[(1, 1)] = -1.0;
                b[(0, 0)] = 1.0;
                b[(1, 0)] = 2.0;
                b[(1, 1)] = 1.0;
                setp(&mut r, 1, 9.0);
                setp(&mut r, 2, 3.0);
                setp(&mut r, 3, 1.0);
                setp(&mut q0, 1, -4.0 / 11.0);
                setp(&mut q0, 2, -4.0 / 11.0);
                setp(&mut q0, 3, 7.0 / 11.0);
                s[(0, 0)] = 3.0;
                s[(1, 0)] = -1.0;
                s[(0, 1)] = 1.0;
                s[(1, 1)] = 7.0;
                ident = *b"0100";
            }
            3 => {
                a[(0, 1)] = 1.0;
                b[(1, 0)] = 1.0;
                setp(&mut q0, 1, 1.0);
                setp(&mut q0, 2, 2.0);
                setp(&mut q0, 3, 4.0);
                x[(0, 0)] = 1.0;
                x[(1, 0)] = 2.0;
                x[(0, 1)] = 2.0;
                x[(1, 1)] = 2.0 + 5f64.sqrt();
                ident = *b"0101";
            }
            4 => {
                a[(0, 1)] = 0.1;
                a[(1, 2)] = 0.01;
                b[(0, 0)] = 1.0;
                b[(2, 1)] = 1.0;
                setp(&mut r, 3, 1.0);
                setp(&mut q0, 1, 1e5);
                setp(&mut q0, 4, 1e3);
                setp(&mut q0, 6, -10.0);
                x[(0, 0)] = 1e5;
                x[(1, 1)] = 1e3;
                ident = *b"0100";
            }
            5..=8 | 10 | 11 | 13 => {
                let name = format!("BB02{g}{e:02}.dat");
                let text = std::fs::read_to_string(data_dir.join(name)).map_err(|_| file_error())?;
                let mut rd = ListReader { lines: text.lines() };
                let mut rows = |z: &mut Mat<f64>, nrow: usize, ncol: usize| -> Result<()> {
                    for i in 0..nrow {
                        let v = rd.read(ncol).ok_or_else(file_error)?;
                        for (j, val) in v.into_iter().enumerate() {
                            z[(i, j)] = val;
                        }
                    }
                    Ok(())
                };
                if e != 13 {
                    rows(&mut a, n, n)?;
                    rows(&mut b, n, m)?;
                }
                match e {
                    5 => {
                        for (k, v) in [(1, 1.87), (4, -0.244), (5, 0.744), (6, 0.205), (8, 0.589), (10, 1.048)] {
                            setp(&mut q0, k, v);
                        }
                    }
                    6 => {
                        for k in [1, 5, 8, 10] {
                            setp(&mut q0, k, 0.01);
                        }
                    }
                    7 => {
                        for i in 0..p {
                            for j in i..n {
                                c[(i, j)] = 1.0;
                            }
                        }
                        c[(0, 2)] = 2.0;
                        c[(0, 3)] = 4.0;
                        c[(1, 3)] = 2.0;
                        for (k, v) in [(1, 2.0), (2, -1.0), (5, 2.0), (6, -1.0), (8, 2.0)] {
                            setp(&mut q0, k, v);
                        }
                    }
                    10 => {
                        c[(0, 0)] = 1.0;
                        c[(1, 4)] = 1.0;
                        setp(&mut q0, 1, 50.0);
                        setp(&mut q0, 3, 50.0);
                    }
                    11 => {
                        a[(9, 9)] = 1.0;
                        a[(10, 10)] = 1.0;
                        c[(0, 5)] = 15.0;
                        c[(1, 6)] = 7.0;
                        c[(1, 7)] = -5.357;
                        c[(1, 8)] = -3.943;
                        c[(2, 9)] = 1.0;
                        c[(3, 10)] = 1.0;
                        for (k, v) in [(1, 0.5), (5, 5.0), (8, 0.5), (10, 5.0)] {
                            setp(&mut q0, k, v);
                        }
                        setp(&mut r, 1, 400.0);
                        setp(&mut r, 3, 700.0);
                    }
                    13 => {
                        rows(&mut a, n - 6, n - 6)?;
                        rows(&mut b, n - 6, m)?;
                        rows(&mut c, m, n - 6)?;
                        for i in 0..6 {
                            a[(20 + i, 20 + i)] = 1.0;
                            c[(6 + i, 20 + i)] = 1.0;
                        }
                        for i in 6..12 {
                            q0[(i, i)] = rd.read(1).ok_or_else(file_error)?[0];
                        }
                        for i in 0..6 {
                            r[(i, i)] = rd.read(1).ok_or_else(file_error)?[0];
                        }
                        for i in 0..6 {
                            for j in 0..20 {
                                a[(i + 20, j)] = -c[(i, j)];
                            }
                        }
                    }
                    _ => {}
                }
                ident = match e {
                    5 | 6 => *b"0101",
                    7 | 10 => *b"0001",
                    8 => *b"0111",
                    _ => *b"0000",
                };
            }
            9 => {
                a[(0, 1)] = 1.0;
                a[(1, 2)] = 1.0;
                a[(3, 4)] = 1.0;
                a[(4, 5)] = 1.0;
                b[(2, 0)] = 1.0;
                b[(5, 1)] = 1.0;
                c[(0, 0)] = 1.0;
                c[(0, 1)] = 1.0;
                c[(1, 3)] = 1.0;
                c[(1, 4)] = -1.0;
                setp(&mut r, 1, 3.0);
                setp(&mut r, 3, 1.0);
                s[(0, 0)] = 1.0;
                s[(1, 0)] = 1.0;
                s[(3, 0)] = 1.0;
                s[(4, 0)] = -1.0;
                ident = *b"0010";
            }
            _ => {
                // e == 12
                for i in 0..10 {
                    a[(i, i + 1)] = 1.0;
                }
                a[(5, 6)] = 0.0;
                a[(7, 8)] = 0.0;
                a[(11, 11)] = 1.0;
                a[(12, 12)] = 1.0;
                a[(11, 0)] = -3.318;
                a[(12, 0)] = -1.5484;
                a[(5, 5)] = 0.7788;
                a[(7, 6)] = -0.4724;
                a[(12, 6)] = 0.3981;
                a[(7, 7)] = 1.3746;
                a[(12, 7)] = 0.5113;
                a[(12, 8)] = 5.7865;
                a[(10, 10)] = 0.8071;
                b[(5, 0)] = 1.0;
                b[(7, 1)] = 1.0;
                c[(0, 0)] = 3.318;
                c[(1, 0)] = 1.5484;
                c[(1, 6)] = -0.3981;
                c[(1, 7)] = -0.5113;
                c[(1, 8)] = -5.7865;
                c[(2, 11)] = 1.0;
                c[(3, 12)] = 1.0;
                for (k, v) in [(1, 0.5), (5, 5.0), (8, 0.5), (10, 5.0)] {
                    setp(&mut q0, k, v);
                }
                setp(&mut r, 1, 400.0);
                setp(&mut r, 3, 700.0);
                ident = *b"0000";
            }
        }
    } else if g == 2 {
        match e {
            1 => {
                if dflt {
                    dpar[0] = 1e6;
                }
                a[(0, 0)] = 4.0;
                a[(1, 0)] = -4.5;
                a[(0, 1)] = 3.0;
                a[(1, 1)] = -3.5;
                b[(0, 0)] = 1.0;
                b[(1, 0)] = -1.0;
                r[(0, 0)] = dpar[0];
                setp(&mut q0, 1, 9.0);
                setp(&mut q0, 2, 6.0);
                setp(&mut q0, 3, 4.0);
                let t = (1.0 + (1.0 + 4.0 * dpar[0]).sqrt()) / 2.0;
                x[(0, 0)] = t * 9.0;
                x[(1, 0)] = t * 6.0;
                x[(0, 1)] = t * 6.0;
                x[(1, 1)] = t * 4.0;
                ident = *b"0100";
            }
            2 => {
                if dflt {
                    dpar[0] = 1e6;
                }
                if dpar[0] == 0.0 {
                    return Err(div_zero());
                }
                a[(0, 0)] = 0.9512;
                a[(1, 1)] = 0.9048;
                b[(0, 0)] = 4.877;
                b[(0, 1)] = 4.877;
                b[(1, 0)] = -1.1895;
                b[(1, 1)] = 3.569;
                setp(&mut r, 1, 1.0 / (3.0 * dpar[0]));
                setp(&mut r, 3, 3.0 * dpar[0]);
                setp(&mut q0, 1, 0.005);
                setp(&mut q0, 3, 0.02);
                ident = *b"0100";
            }
            3 => {
                if dflt {
                    dpar[0] = 1e6;
                }
                a[(0, 1)] = dpar[0];
                b[(1, 0)] = 1.0;
                x[(0, 0)] = 1.0;
                x[(1, 1)] = 1.0 + dpar[0] * dpar[0];
                ident = *b"0111";
            }
            4 => {
                if dflt {
                    dpar[0] = 1e6;
                }
                a[(1, 1)] = 1.0;
                a[(2, 2)] = 3.0;
                let d = dpar[0];
                for k in 0..3 {
                    r[(k, k)] = d;
                    q0[(k, k)] = d;
                }
                let t = 2.0 / 3.0;
                c = Mat::from_fn(p, n, |i, j| if i == j { 1.0 - t } else { -t });
                congruence(&c, &mut a);
                x[(0, 0)] = d;
                x[(1, 1)] = d * (1.0 + 5f64.sqrt()) / 2.0;
                x[(2, 2)] = d * (9.0 + 85f64.sqrt()) / 2.0;
                congruence(&c, &mut x);
                ident = *b"1000";
            }
            _ => {
                if dflt {
                    *dpar = [1e8, 1.0, 1.0, 0.25];
                }
                if dpar[0] == 0.0 {
                    return Err(div_zero());
                }
                let t = dpar[1] / dpar[0];
                let beta = dpar[2] * t;
                let alpha = 1.0 - t;
                a[(0, 0)] = alpha;
                for i in 1..n {
                    a[(i, i - 1)] = 1.0;
                }
                b[(0, 0)] = beta;
                c[(0, 3)] = 1.0;
                r[(0, 0)] = dpar[3];
                if beta == 0.0 {
                    return Err(div_zero());
                }
                x = Mat::identity(n, n);
                let b2 = beta * beta;
                let t = dpar[3] * (alpha + 1.0) * (alpha - 1.0) + b2;
                x[(0, 0)] = (t + (t * t + 4.0 * b2 * dpar[3]).sqrt()) / 2.0 / b2;
                ident = *b"0010";
            }
        }
    } else {
        // g == 4, e == 1
        if dflt {
            dpar[0] = 1.0;
        }
        for i in 0..n - 1 {
            a[(i, i + 1)] = 1.0;
        }
        b[(n - 1, 0)] = 1.0;
        r[(0, 0)] = dpar[0];
        for i in 0..n {
            x[(i, i)] = (i + 1) as f64;
        }
        ident = *b"0110";
    }

    // Identity factors as flagged by IDENT.
    if ident[0] == b'1' {
        b = Mat::from_fn(n, m, |i, j| if i == j { 1.0 } else { 0.0 });
    }
    if ident[1] == b'1' {
        c = Mat::from_fn(p, n, |i, j| if i == j { 1.0 } else { 0.0 });
    }
    if ident[2] == b'1' {
        q0 = Mat::identity(p, p);
    }
    if ident[3] == b'1' {
        r = Mat::identity(m, m);
    }

    let rout = if bpar[3] {
        // G = B R^{-1} B^T via Cholesky of R (DPPTRF/DPPTRI).
        let rinv = if ident[3] == b'0' {
            let llt = r.llt(Side::Lower).map_err(|_| Error::Computation {
                info: 3,
                reason: "R is singular, G cannot be computed",
            })?;
            llt.inverse()
        } else {
            r.clone()
        };
        if ident[0] == b'0' {
            let mut t = Mat::<f64>::zeros(n, m);
            matmul(t.as_mut(), Accum::Replace, b.as_ref(), rinv.as_ref(), 1.0, Par::Seq);
            let mut gm = Mat::<f64>::zeros(n, n);
            matmul(gm.as_mut(), Accum::Replace, t.as_ref(), b.transpose(), 1.0, Par::Seq);
            gm
        } else {
            rinv
        }
    } else {
        r
    };
    let qout = if bpar[0] {
        if ident[1] == b'0' {
            let mut t = Mat::<f64>::zeros(n, p);
            matmul(t.as_mut(), Accum::Replace, c.transpose(), q0.as_ref(), 1.0, Par::Seq);
            let mut qm = Mat::<f64>::zeros(n, n);
            matmul(qm.as_mut(), Accum::Replace, t.as_ref(), c.as_ref(), 1.0, Par::Seq);
            qm
        } else {
            q0
        }
    } else {
        q0
    };

    let chpar = match g {
        1 => NOTES1[e - 1],
        2 => NOTES2[e - 1],
        _ => NOTES4,
    }
    .to_string();
    let vec = [true, true, true, true, !bpar[3], !bpar[0], true, true, bpar[6], has_x];
    Ok(Bb02adOutput {
        chpar,
        vec,
        n,
        m,
        p,
        a,
        b,
        c,
        q: store(qout, bpar[1], bpar[2]),
        r: store(rout, bpar[4], bpar[5]),
        s: bpar[6].then_some(s),
        x: has_x.then_some(x),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [bool; 7] = [true; 7];

    fn data_dir() -> std::path::PathBuf {
        let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("slicot/benchmark_data");
        if local.exists() { local } else { "/projects/RLICOT/slicot/benchmark_data".into() }
    }

    fn residual(o: &Bb02adOutput) -> f64 {
        // DARE residual with S = 0 via G form: X - A^T X (I + G X)^{-1} A - Q.
        let n = o.n;
        let g = o.r.to_full(n);
        let q = o.q.to_full(n);
        let x = o.x.as_ref().unwrap();
        let ig = Mat::<f64>::identity(n, n) + &g * x;
        let inv = ig.partial_piv_lu().inverse();
        let res = x - o.a.transpose() * x * inv * &o.a - q;
        res.norm_max() / x.norm_max().max(1.0)
    }

    #[test]
    fn exact_solutions_satisfy_dare() {
        let mut bp = ALL;
        bp[6] = false;
        for nr in [(1, 3), (1, 4), (2, 1), (2, 3), (2, 4), (2, 5), (4, 1)] {
            if nr == (1, 4) {
                continue; // R singular: G not defined.
            }
            let mut dpar = [0.0; 4];
            let mut ipar = [5, 0, 0];
            let o = bb02ad(Bb02Def::Default, nr, &mut dpar, &mut ipar, &bp, Path::new(".")).unwrap();
            assert!(residual(&o) < 1e-8, "{nr:?}: {}", residual(&o));
        }
    }

    #[test]
    fn singular_r_and_bad_args() {
        let mut dpar = [0.0; 4];
        let mut ipar = [0; 3];
        let e = bb02ad(Bb02Def::Default, (1, 1), &mut dpar, &mut ipar, &ALL, Path::new("."));
        assert!(matches!(e, Err(Error::Computation { info: 3, .. })));
        for nr in [(0, 1), (3, 1), (1, 14), (2, 0)] {
            assert!(matches!(
                bb02ad(Bb02Def::Default, nr, &mut dpar, &mut ipar, &ALL, Path::new(".")),
                Err(Error::IllegalArgument(_))
            ));
        }
        let mut ipar = [0; 3];
        assert!(bb02ad(Bb02Def::NoDefault, (4, 1), &mut dpar, &mut ipar, &ALL, Path::new(".")).is_err());
        let mut dpar = [0.0; 4];
        let e = bb02ad(Bb02Def::NoDefault, (2, 2), &mut dpar, &mut ipar, &ALL, Path::new("."));
        assert!(matches!(e, Err(Error::Computation { info: 2, .. })));
        let e = bb02ad(Bb02Def::Default, (1, 5), &mut dpar, &mut ipar, &ALL, Path::new("/nonexistent"));
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
    }

    #[test]
    fn packed_storage_and_factors() {
        let bp = [false, false, true, false, false, false, true];
        let mut dpar = [0.0; 4];
        let mut ipar = [0; 3];
        let o = bb02ad(Bb02Def::Default, (1, 2), &mut dpar, &mut ipar, &bp, Path::new(".")).unwrap();
        assert_eq!(o.q, SymStore::PackedUpper(vec![-4.0 / 11.0, -4.0 / 11.0, 7.0 / 11.0]));
        assert_eq!(o.r, SymStore::PackedLower(vec![9.0, 3.0, 1.0]));
        assert_eq!(o.c[(0, 0)], 1.0);
        assert_eq!(o.vec[4..6], [true, true]);
    }

    #[test]
    fn file_examples_load() {
        let dir = data_dir();
        if !dir.exists() {
            return;
        }
        for (e, n) in [(5, 4), (6, 4), (7, 4), (8, 5), (10, 9), (11, 11), (13, 26)] {
            let mut dpar = [0.0; 4];
            let mut ipar = [0; 3];
            let o = bb02ad(Bb02Def::Default, (1, e), &mut dpar, &mut ipar, &ALL, &dir).unwrap();
            assert_eq!(o.n, n);
            assert!(o.a.norm_max() > 0.0 && o.b.norm_max() > 0.0);
        }
    }
}
