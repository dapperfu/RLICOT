//! BB01AD: CAREX benchmark examples for continuous-time algebraic Riccati equations (SSS-BB01AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dpttrf::dpttrf;
use crate::la::dpttrs::dpttrs;
use crate::m::ma02::{ma02dd_pack, ma02dd_unpack, ma02ed};
use crate::types::Uplo;
use faer::Mat;
use faer::linalg::solvers::DenseSolveCore;

/// Whether BB01AD uses the caller's parameters or the defaults (Fortran DEF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bb01adDef {
    /// DEF = 'N': use the values in `dpar` and `ipar`.
    NonDefault,
    /// DEF = 'D': use (and return in `dpar`/`ipar`) the default parameters.
    Default,
}

/// Storage of a returned symmetric matrix (Fortran BPAR(2:3) and BPAR(5:6)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymStorage {
    /// Conventional full storage.
    Full,
    /// Upper triangle packed by columns.
    PackedUpper,
    /// Lower triangle packed by columns.
    PackedLower,
}

/// A symmetric matrix in the storage requested by [`SymStorage`].
#[derive(Debug, Clone, PartialEq)]
pub enum SymMat {
    Full(Mat<f64>),
    Packed(Vec<f64>),
}

/// Output form options (Fortran BPAR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bb01adForm {
    /// BPAR(1): return G itself (true) or its factors B and R (false).
    pub g_unfactored: bool,
    /// BPAR(2:3): storage of the matrix returned in `g` (G or R).
    pub g_storage: SymStorage,
    /// BPAR(4): return Q itself (true) or its factors C and W (false).
    pub q_unfactored: bool,
    /// BPAR(5:6): storage of the matrix returned in `q` (Q or W).
    pub q_storage: SymStorage,
}

/// A generated CARE `0 = Q + A'X + XA - XGX`.
#[derive(Debug, Clone, PartialEq)]
pub struct Bb01adExample {
    /// Order N of A.
    pub n: usize,
    /// Columns M of B.
    pub m: usize,
    /// Rows P of C.
    pub p: usize,
    pub a: Mat<f64>,
    /// B (N-by-M) when G is returned factored (VEC(5)).
    pub b: Option<Mat<f64>>,
    /// C (P-by-N) when Q is returned factored (VEC(6)).
    pub c: Option<Mat<f64>>,
    /// G (N-by-N) or R (M-by-M).
    pub g: SymMat,
    /// Q (N-by-N) or W (P-by-P).
    pub q: SymMat,
    /// Exact solution X when available (VEC(9)).
    pub x: Option<Mat<f64>>,
    /// Short description of the example (output CHPAR).
    pub note: &'static str,
}

const NEX: [usize; 4] = [6, 9, 2, 4];
const NDEF: [&[usize]; 4] = [
    &[2, 2, 4, 8, 9, 30],
    &[2, 2, 2, 2, 2, 3, 4, 4, 55],
    &[20, 64],
    &[21, 100, 30, 211],
];
const MDEF: [&[usize]; 2] = [&[1, 1, 2, 2, 3, 3], &[1, 2, 1, 2, 1, 3, 1, 1, 2]];
const PDEF: [&[usize]; 2] = [&[2, 2, 4, 8, 9, 5], &[1, 1, 2, 2, 2, 3, 2, 1, 10]];
/// Purpose: Default parameters of the benchmark examples, from BB01AD.f's PARDEF DATA.
/// Constraints: Fortran writes these as .1Dk = 10^(k-1): `.1D7` is 1e6, `.1D-5` is 1e-6.
/// Reference: plans/20261219_211924_check-known-mismatches.md
const PARDEF: [&[f64]; 4] = [
    &[0.0; 6],
    &[1e-6, 1e-8, 1e6, 1e-7, 0.0, 1e6, 1e-6, 1e-6, 1.0],
    &[0.0, 0.0],
    &[1.0, 1e-2, 4.0, 0.0],
];
const NOTES: [&[&str]; 4] = [
    &[
        "Laub 1979, Ex.1",
        "Laub 1979, Ex.2: uncontrollable-unobservable data",
        "Beale/Shafai 1989: model of L-1011 aircraft",
        "Bhattacharyya et al. 1983: binary distillation column",
        "Patnaik et al. 1980: tubular ammonia reactor",
        "Davison/Gesing 1978: J-100 jet engine",
    ],
    &[
        "Arnold/Laub 1984, Ex.1: (A,B) unstabilizable as EPS -> 0",
        "Arnold/Laub 1984, Ex.3: control weighting matrix singular as EPS -> 0",
        "Kenney/Laub/Wette 1989, Ex.2: ARE ill conditioned for EPS -> oo",
        "Bai/Qian 1994: ill-conditioned Hamiltonian for EPS -> 0",
        "Laub 1992: H-infinity problem, eigenvalues  +/- EPS +/- i",
        "Petkov et al. 1987: increasingly badly scaled Hamiltonian as EPS -> oo",
        "Chow/Kokotovic 1976: magnetic tape control system",
        "Arnold/Laub 1984, Ex.2: poor sep. of closed-loop spectrum as EPS -> 0",
        "IFAC Benchmark Problem #90-06: LQG design for modified Boing B-767 at flutter condition",
    ],
    &[
        "Laub 1979, Ex.4: string of high speed vehicles",
        "Laub 1979, Ex.5: circulant matrices",
    ],
    &[
        "Laub 1979, Ex.6: ill-conditioned Riccati equation",
        "Rosen/Wang 1992: lq control of 1-dimensional heat flow",
        "Hench et al. 1995: coupled springs, dashpots and masses",
        "Lang/Penzl 1994: rotating axle",
    ],
];

/// Fortran list-directed READ over a data file: each read starts a new
/// record, may span records, and discards the rest of its last record.
struct Records<'a> {
    lines: std::str::Lines<'a>,
}

impl Records<'_> {
    fn read(&mut self, k: usize) -> Option<Vec<f64>> {
        let mut out = Vec::with_capacity(k);
        loop {
            let line = self.lines.next()?;
            for tok in line
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|t| !t.is_empty())
            {
                if tok.starts_with('/') {
                    return None;
                }
                let (rep, val) = match tok.split_once('*') {
                    Some((r, v)) => (r.parse::<usize>().ok()?, v),
                    None => (1, tok),
                };
                let v = parse_real(val)?;
                for _ in 0..rep {
                    out.push(v);
                }
                if out.len() >= k {
                    out.truncate(k);
                    return Some(out);
                }
            }
            if out.len() >= k {
                return Some(out);
            }
        }
    }
}

/// Fortran real constant: D or E exponent, or a signed exponent with no letter (`0.12317-02`).
fn parse_real(tok: &str) -> Option<f64> {
    let mut s = tok.replace(['D', 'd', 'E'], "e");
    if !s.contains('e') {
        if let Some(k) = s
            .char_indices()
            .skip(1)
            .find(|&(_, c)| c == '+' || c == '-')
            .map(|(k, _)| k)
        {
            s.insert(k, 'e');
        }
    }
    s.parse().ok()
}

fn file_error() -> Error {
    Error::Computation {
        info: 1,
        reason: "data file missing or in wrong format",
    }
}

fn div_zero() -> Error {
    Error::Computation {
        info: 2,
        reason: "division by zero",
    }
}

fn unpack_lower(ap: &[f64], n: usize) -> Mat<f64> {
    let mut a = Mat::<f64>::zeros(n, n);
    ma02dd_unpack(Uplo::Lower, ap, a.as_mut()).unwrap();
    ma02ed(Uplo::Lower, a.as_mut()).unwrap();
    a
}

fn symmetrize(mut a: Mat<f64>) -> Mat<f64> {
    ma02ed(Uplo::Lower, a.as_mut()).unwrap();
    a
}

fn store(a: Mat<f64>, storage: SymStorage) -> SymMat {
    let n = a.nrows();
    let mut ap = vec![0.0; n * (n + 1) / 2];
    match storage {
        SymStorage::Full => return SymMat::Full(a),
        SymStorage::PackedUpper => ma02dd_pack(Uplo::Upper, a.as_ref(), &mut ap).unwrap(),
        SymStorage::PackedLower => ma02dd_pack(Uplo::Lower, a.as_ref(), &mut ap).unwrap(),
    }
    SymMat::Packed(ap)
}

/// BB01AD: generate example `nr = [group, number]` of the CAREX collection
/// (groups 1..=4 with 6, 9, 2 and 4 examples).
///
/// `dpar` (DPAR) and `ipar` (IPAR) are input parameters and are overwritten
/// as documented for the Fortran routine; on success `ipar` holds `[n, m, p]`.
/// `def` is ignored for group 1. `form` selects factored/unfactored output and
/// the storage of the symmetric matrices.
///
/// Examples 1.3-1.6, 2.9 and 4.4 read a data file. Its contents are passed in
/// `data` (instead of a file name): `BB01103.dat`..`BB01106.dat`,
/// `BB012091.dat` (2.9, `ipar[0] != 2`), `BB012092.dat` (2.9, `ipar[0] == 2`),
/// `BB01404.dat` or a user file with the vectors mu, delta, gamma, kappa (4.4).
/// `data` is not referenced for the other examples.
///
/// Errors: `IllegalArgument("NR")`, `IllegalArgument("IPAR")` for an order
/// below 1 (and, to keep indices in range, below 2 for examples 4.3 and 4.4);
/// `Computation` INFO = 1 for missing or malformed data, 2 for a division by
/// zero, 3 when R is not positive definite and G = B*inv(R)*B' is requested.
///
/// Purpose: Generate the CAREX benchmark CAREs of the SLICOT collection.
/// Rationale: Data files are passed as text so the routine does no file I/O.
/// Reference: Req: SSS-BB01AD, plans/20261218_173616_complete-slicot-port.md
pub fn bb01ad(
    def: Bb01adDef,
    nr: [usize; 2],
    dpar: &mut [f64; 7],
    ipar: &mut [usize; 3],
    form: Bb01adForm,
    data: Option<&str>,
) -> Result<Bb01adExample> {
    let (g1, g2) = (nr[0], nr[1]);
    if !(1..=4).contains(&g1) || g2 < 1 || g2 > NEX[g1 - 1] {
        return Err(Error::IllegalArgument("NR"));
    }
    let (gi, ei) = (g1 - 1, g2 - 1);
    let user = def == Bb01adDef::NonDefault;
    let mut l = 0;
    if g1 > 2 {
        if !user {
            ipar[0] = NDEF[gi][ei];
        }
        if ipar[0] < 1 {
            return Err(Error::IllegalArgument("IPAR"));
        }
        let k = ipar[0];
        l = k;
        *ipar = match (g1, g2) {
            (3, 1) => [2 * k - 1, k, k - 1],
            (3, 2) => [k, k, k],
            (4, 3) => [2 * k, 2, 2 * k],
            (4, 4) => [2 * k - 1, k, k],
            _ => [k, 1, 1],
        };
        if g1 == 4 && g2 >= 3 && l < 2 {
            return Err(Error::IllegalArgument("IPAR"));
        }
    } else if g1 == 2 && g2 == 9 && ipar[0] == 2 {
        *ipar = [NDEF[gi][ei], MDEF[gi][ei], 3];
    } else {
        *ipar = [NDEF[gi][ei], MDEF[gi][ei], PDEF[gi][ei]];
    }
    let [n, m, p] = *ipar;
    if !user {
        dpar[0] = PARDEF[gi][ei];
    }

    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, m);
    let mut c = Mat::<f64>::zeros(p, n);
    let mut gp = vec![0.0; m * (m + 1) / 2];
    let mut qp = vec![0.0; (p * (p + 1) / 2).max(n * (n + 1) / 2)];
    let mut x = Mat::<f64>::zeros(n, n);
    let recs = || {
        data.map(|s| Records { lines: s.lines() })
            .ok_or_else(file_error)
    };
    let d1 = dpar[0];
    // IDENT flags: B = I, C = I, W = I, R = I.
    let ident: [bool; 4];

    match (g1, g2) {
        (1, 1) => {
            a[(0, 1)] = 1.0;
            b[(1, 0)] = 1.0;
            qp[0] = 1.0;
            qp[2] = 2.0;
            ident = [false, true, false, true];
            x = Mat::from_fn(n, n, |i, j| if i == j { 2.0 } else { 1.0 });
        }
        (1, 2) => {
            a[(0, 0)] = 4.0;
            a[(1, 0)] = -4.5;
            a[(0, 1)] = 3.0;
            a[(1, 1)] = -3.5;
            b = Mat::from_fn(n, m, |i, j| if i == j { 1.0 } else { -1.0 });
            qp[..3].copy_from_slice(&[9.0, 6.0, 4.0]);
            ident = [false, true, false, true];
            let t = 1.0 + 2f64.sqrt();
            x = Mat::from_fn(n, n, |i, j| if i == j { 4.0 * t } else { 6.0 * t });
            x[(0, 0)] = 9.0 * t;
        }
        (1, _) => {
            ident = match g2 {
                3 | 4 => [false, true, false, true],
                5 => [false, true, true, true],
                _ => [false, false, true, true],
            };
            let mut r = recs()?;
            for i in 0..n {
                let row = r.read(n).ok_or_else(file_error)?;
                for j in 0..n {
                    a[(i, j)] = row[j];
                }
            }
            for i in 0..n {
                let row = r.read(m).ok_or_else(file_error)?;
                for j in 0..m {
                    b[(i, j)] = row[j];
                }
            }
            if g2 <= 4 {
                let mut w = Mat::<f64>::zeros(n, n);
                for i in 0..n {
                    let row = r.read(n).ok_or_else(file_error)?;
                    for j in 0..n {
                        w[(j, i)] = row[j];
                    }
                }
                ma02dd_pack(Uplo::Lower, w.as_ref(), &mut qp).unwrap();
            } else if g2 == 6 {
                for i in 0..p {
                    let row = r.read(n).ok_or_else(file_error)?;
                    for j in 0..n {
                        c[(i, j)] = row[j];
                    }
                }
            }
        }
        (2, 1) => {
            a[(0, 0)] = 1.0;
            a[(1, 1)] = -2.0;
            b[(0, 0)] = d1;
            c = Mat::from_fn(p, n, |i, j| if i <= j { 1.0 } else { 0.0 });
            ident = [false, false, true, true];
            if d1 == 0.0 {
                return Err(div_zero());
            }
            let t = 1f64.hypot(d1);
            x[(0, 0)] = (1.0 + t) / d1 / d1;
            x[(1, 0)] = 1.0 / (2.0 + t);
            x[(0, 1)] = x[(1, 0)];
            let tt = d1 * x[(0, 1)];
            x[(1, 1)] = (1.0 - tt) * (1.0 + tt) / 4.0;
        }
        (2, 2) => {
            a[(0, 0)] = -0.1;
            a[(1, 1)] = -0.02;
            b[(0, 0)] = 0.1;
            b[(1, 0)] = 0.001;
            b[(1, 1)] = 0.01;
            gp.iter_mut().for_each(|v| *v = 1.0);
            gp[0] += d1;
            c[(0, 0)] = 10.0;
            c[(0, 1)] = 100.0;
            ident = [false, false, true, false];
        }
        (2, 3) => {
            a[(0, 1)] = d1;
            b[(1, 0)] = 1.0;
            ident = [false, true, true, true];
            if d1 == 0.0 {
                return Err(div_zero());
            }
            let t = (1.0 + 2.0 * d1).sqrt();
            x = Mat::from_fn(n, n, |i, j| if i == j { t } else { 1.0 });
            x[(0, 0)] /= d1;
        }
        (2, 4) => {
            let t = d1 + 1.0;
            a = Mat::from_fn(n, n, |i, j| if i == j { t } else { 1.0 });
            qp[0] = d1 * d1;
            qp[2] = qp[0];
            ident = [true, true, false, true];
            x[(0, 0)] = (2.0 * t + 2f64.sqrt() * ((t * t + 1.0).sqrt() + d1)) / 2.0;
            x[(1, 1)] = x[(0, 0)];
            let tt = x[(0, 0)] - t;
            if tt == 0.0 {
                return Err(div_zero());
            }
            x[(1, 0)] = x[(0, 0)] / tt;
            x[(0, 1)] = x[(1, 0)];
        }
        (2, 5) => {
            a[(0, 0)] = 3.0 - d1;
            a[(1, 0)] = 4.0;
            a[(0, 1)] = 1.0;
            a[(1, 1)] = 2.0 - d1;
            b.fill(1.0);
            qp[..3].copy_from_slice(&[4.0 * d1 - 11.0, 2.0 * d1 - 5.0, 2.0 * d1 - 2.0]);
            ident = [false, true, false, true];
            x.fill(1.0);
            x[(0, 0)] = 2.0;
        }
        (2, 6) => {
            if d1 == 0.0 {
                return Err(div_zero());
            }
            for i in 0..3 {
                a[(i, i)] = d1 * (i + 1) as f64;
            }
            let t = 2.0 / 3.0;
            c = Mat::from_fn(p, n, |i, j| if i == j { 1.0 - t } else { -t });
            a = &c * &a * &c;
            gp[0] = d1;
            gp[3] = d1;
            gp[5] = d1;
            qp[0] = 1.0 / d1;
            qp[3] = 1.0;
            qp[5] = d1;
            ident = [true, false, false, false];
            let t = d1 * d1;
            x[(0, 0)] = t + (t * t + 1.0).sqrt();
            x[(1, 1)] = 2.0 * t + (4.0 * t * t + d1).sqrt();
            x[(2, 2)] = 3.0 * t + d1 * (9.0 * t + 1.0).sqrt();
            x = &c * &x * &c;
        }
        (2, 7) => {
            if d1 == 0.0 {
                return Err(div_zero());
            }
            a[(0, 1)] = 0.4;
            a[(1, 2)] = 0.345;
            a[(2, 1)] = -0.524 / d1;
            a[(2, 2)] = -0.465 / d1;
            a[(2, 3)] = 0.262 / d1;
            a[(3, 3)] = -1.0 / d1;
            b[(3, 0)] = 1.0 / d1;
            c[(0, 0)] = 1.0;
            c[(1, 2)] = 1.0;
            ident = [false, false, true, true];
        }
        (2, 8) => {
            a[(0, 0)] = -d1;
            a[(1, 0)] = -1.0;
            a[(0, 1)] = 1.0;
            a[(1, 1)] = -d1;
            a[(2, 2)] = d1;
            a[(3, 2)] = -1.0;
            a[(2, 3)] = 1.0;
            a[(3, 3)] = d1;
            b = Mat::from_fn(n, m, |i, j| if i >= j { 1.0 } else { 0.0 });
            c = Mat::from_fn(p, n, |i, j| if i <= j { 1.0 } else { 0.0 });
            ident = [false, false, true, true];
        }
        (2, _) => {
            let mut r = recs()?;
            let kalman = p != 10;
            let put = |a: &mut Mat<f64>, i: usize, j: usize, v: f64| {
                if kalman { a[(j, i)] = v } else { a[(i, j)] = v }
            };
            for i in (0..27).step_by(2).chain((29..44).step_by(2)) {
                let v = r.read(4).ok_or_else(file_error)?;
                put(&mut a, i, i, v[0]);
                put(&mut a, i, i + 1, v[1]);
                put(&mut a, i + 1, i, v[2]);
                put(&mut a, i + 1, i + 1, v[3]);
            }
            for i in 0..n {
                let v = r.read(n - 45).ok_or_else(file_error)?;
                for (k, j) in (45..n).enumerate() {
                    put(&mut a, i, j, v[k]);
                }
            }
            a[(28, 28)] = -5.301;
            if !kalman {
                b[(47, 0)] = 8e5;
                b[(50, 1)] = 8e5;
                gp[0] = 364.7;
                gp[2] = 14.59;
                for i in 0..6 {
                    let v = r.read(45).ok_or_else(file_error)?;
                    for j in 0..45 {
                        c[(i, j)] = v[j];
                    }
                }
                c[(6, 46)] = 1.0;
                c[(7, 45)] = 1.0;
                c[(8, 49)] = 1.0;
                c[(9, 48)] = 1.0;
                qp[10] = 0.376e-13;
                qp[19] = 0.120e-12;
                qp[40] = 0.245e-11;
            } else {
                for j in 0..m {
                    let v = r.read(n).ok_or_else(file_error)?;
                    for i in 0..n {
                        b[(i, j)] = v[i];
                    }
                }
                gp[0] = 0.685e-5;
                gp[2] = 373.0;
                c[(0, 51)] = 0.3713;
                c[(0, 52)] = 1.245;
                c[(1, 47)] = 8e5;
                c[(1, 53)] = 1.0;
                c[(2, 50)] = 8e5;
                c[(2, 54)] = 1.0;
                qp[0] = 0.28224e5;
                qp[3] = 0.2742e-4;
                qp[5] = 0.6854e-3;
            }
            ident = [false; 4];
        }
        (3, 1) => {
            for i in 0..n {
                if i % 2 == 0 {
                    a[(i, i)] = -1.0;
                    b[(i, i / 2)] = 1.0;
                } else {
                    a[(i, i - 1)] = 1.0;
                    a[(i, i + 1)] = -1.0;
                    c[(i / 2, i)] = 1.0;
                }
            }
            let mut k = 0;
            for i in (1..=p).rev() {
                qp[k] = 10.0;
                k += i;
            }
            ident = [false, false, false, true];
        }
        (3, _) => {
            for i in 0..n {
                a[(i, i)] = -2.0;
                if i + 1 < n {
                    a[(i, i + 1)] = 1.0;
                    a[(i + 1, i)] = 1.0;
                }
            }
            a[(0, n - 1)] = 1.0;
            a[(n - 1, 0)] = 1.0;
            ident = [true; 4];
            let t = 2.0 * std::f64::consts::PI / n as f64;
            let cs: Vec<f64> = (0..n).map(|i| (t * i as f64).cos()).collect();
            let ev: Vec<f64> = cs
                .iter()
                .map(|&c| -2.0 + 2.0 * c + (5.0 + 4.0 * c * (c - 2.0)).sqrt())
                .collect();
            let col: Vec<f64> = (0..n)
                .map(|j| {
                    (0..n)
                        .map(|i| ev[i] * (t * i as f64 * j as f64).cos())
                        .sum::<f64>()
                        / n as f64
                })
                .collect();
            x = Mat::from_fn(n, n, |i, j| col[(i + n - j) % n]);
        }
        (4, 1) => {
            if !user {
                dpar[0] = 1.0;
                dpar[1] = 1.0;
            }
            for i in 0..n - 1 {
                a[(i, i + 1)] = 1.0;
            }
            b[(n - 1, 0)] = 1.0;
            c[(0, 0)] = 1.0;
            qp[0] = dpar[0];
            gp[0] = dpar[1];
            ident = [false; 4];
        }
        (4, 2) => {
            let app = (n + 1) as f64;
            if !user {
                dpar[0] = PARDEF[gi][ei];
                dpar[1..].copy_from_slice(&[1.0, 1.0, 0.2, 0.3, 0.2, 0.3]);
            }
            let t = -dpar[0] * app;
            for i in 0..n {
                a[(i, i)] = 2.0 * t;
                if i + 1 < n {
                    a[(i + 1, i)] = -t;
                    a[(i, i + 1)] = -t;
                }
            }
            let t = 1.0 / (6.0 * app);
            let mut d = vec![4.0 * t; n];
            let mut e = vec![t; n - 1];
            dpttrf(&mut d, &mut e)?;
            dpttrs(&d, &e, a.as_mut())?;
            let hat = |lo: f64, hi: f64, i: f64| -> f64 {
                let (v1, v2) = (lo.max((i - 1.0) / app), hi.min((i + 1.0) / app));
                if v1 >= v2 {
                    return 0.0;
                }
                let mut s = v2 - v1;
                let t = v2.min(i / app);
                if v1 < t {
                    s += app * (t * t - v1 * v1) / 2.0;
                    s += i * (v1 - t);
                }
                let t = v1.max(i / app);
                if t < v2 {
                    s -= app * (v2 * v2 - t * t) / 2.0;
                    s -= i * (t - v2);
                }
                s
            };
            for i in 0..n {
                let fi = (i + 1) as f64;
                b[(i, 0)] = dpar[1] * hat(dpar[3], dpar[4], fi);
                c[(0, i)] = dpar[2] * hat(dpar[5], dpar[6], fi);
            }
            dpttrs(&d, &e, b.as_mut())?;
            ident = [false, false, true, true];
        }
        (4, 3) => {
            if !user {
                dpar[0] = PARDEF[gi][ei];
                dpar[1] = 4.0;
                dpar[2] = 1.0;
            }
            if dpar[0] == 0.0 {
                return Err(div_zero());
            }
            for i in 0..l {
                a[(i, l + i)] = 1.0;
            }
            let t = dpar[2] / dpar[0];
            a[(l, 0)] = -t;
            a[(l, 1)] = t;
            a[(n - 1, l - 2)] = t;
            a[(n - 1, l - 1)] = -t;
            for i in 1..l - 1 {
                a[(l + i, i)] = -2.0 * t;
                a[(l + i, i + 1)] = t;
                a[(l + i, i - 1)] = t;
            }
            for i in 0..l {
                a[(l + i, l + i)] = -dpar[1] / dpar[0];
            }
            b[(l, 0)] = 1.0 / dpar[0];
            b[(n - 1, m - 1)] = -1.0 / dpar[0];
            ident = [false, true, true, true];
        }
        _ => {
            // Example 4.4: w = [mu(1..L), delta(1..L), gamma(1..L-1), kappa(1..L-1)].
            let w = recs()?.read(4 * l - 2).ok_or_else(file_error)?;
            let w = |k: usize| w[k - 1];
            for i in 1..l {
                a[(l + i - 1, i)] = 1.0;
            }
            let mut pos = 2 * l + 1;
            a[(0, 1)] = -w(pos) / w(1);
            for i in 2..=l {
                let (t, tt) = (w(pos) / w(i - 1), w(pos) / w(i));
                if i > 2 {
                    a[(i - 2, i - 1)] = t;
                }
                a[(i - 1, i - 1)] = -(t + tt);
                if i < l {
                    a[(i, i - 1)] = tt;
                }
                pos += 1;
            }
            let pos = l;
            let mut t = w(pos + 1) / w(1);
            a[(0, 0)] = -t;
            for i in 2..=l {
                let tt = t;
                t = w(pos + i) / w(i);
                let sum = tt - t;
                a[(i - 1, 0)] = -sum;
                a[(i - 1, i - 1)] -= t;
                for j in 2..=i.saturating_sub(2) {
                    a[(i - 1, j - 1)] = sum;
                }
                if i > 2 {
                    a[(i - 1, i - 2)] += sum;
                }
            }
            let mut pos = 3 * l;
            a[(0, l)] = -w(3 * l) / w(1);
            for i in 2..=l {
                let (t, tt) = (w(pos) / w(i - 1), w(pos) / w(i));
                if i > 2 {
                    a[(i - 2, l + i - 2)] = t;
                }
                a[(i - 1, l + i - 2)] = -(t + tt);
                if i < l {
                    a[(i, l + i - 2)] = tt;
                }
                pos += 1;
            }
            b[(0, 0)] = 1.0 / w(1);
            for i in 1..=l {
                let t = 1.0 / w(i);
                if i > 1 {
                    b[(i - 1, i - 1)] = -t;
                }
                if i < l {
                    b[(i, i - 1)] = t;
                }
            }
            c[(0, 0)] = 1.0;
            qp[0] = 1.0;
            let pos = 2 * l - 1;
            let mut k = l;
            for i in 2..=l {
                let (t, tt) = (w(pos + i), w(pos + l + i - 1));
                c[(i - 1, i - 1)] = t;
                c[(i - 1, l + i - 2)] = tt;
                qp[k] = 1.0 / (t * t + tt * tt);
                k += l - i + 1;
            }
            ident = [false, false, false, true];
        }
    }
    let [b_id, c_id, w_id, r_id] = ident;

    let (g, b_out) = if form.g_unfactored {
        let g = if !r_id {
            let r = unpack_lower(&gp, m);
            let rinv = r
                .llt(faer::Side::Lower)
                .map_err(|_| Error::Computation {
                    info: 3,
                    reason: "R is not positive definite",
                })?
                .inverse();
            if b_id {
                rinv
            } else {
                symmetrize(&b * &rinv * b.transpose())
            }
        } else if !b_id {
            symmetrize(&b * b.transpose())
        } else {
            Mat::identity(n, n)
        };
        (g, None)
    } else {
        if b_id {
            b = Mat::from_fn(n, m, |i, j| if i == j { 1.0 } else { 0.0 });
        }
        let r = if r_id {
            Mat::identity(m, m)
        } else {
            unpack_lower(&gp, m)
        };
        (r, Some(b))
    };
    let (q, c_out) = if form.q_unfactored {
        let q = if !w_id {
            let w = unpack_lower(&qp, p);
            if c_id {
                w
            } else {
                symmetrize(c.transpose() * &w * &c)
            }
        } else if !c_id {
            symmetrize(c.transpose() * &c)
        } else {
            Mat::identity(n, n)
        };
        (q, None)
    } else {
        if c_id {
            c = Mat::from_fn(p, n, |i, j| if i == j { 1.0 } else { 0.0 });
        }
        let w = if w_id {
            Mat::identity(p, p)
        } else {
            unpack_lower(&qp, p)
        };
        (w, Some(c))
    };
    let has_x = matches!((g1, g2), (1, 1) | (1, 2) | (2, 1) | (2, 3..=6) | (3, 2));
    Ok(Bb01adExample {
        n,
        m,
        p,
        a,
        b: b_out,
        c: c_out,
        g: store(g, form.g_storage),
        q: store(q, form.q_storage),
        x: has_x.then_some(x),
        note: NOTES[gi][ei],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: Bb01adForm = Bb01adForm {
        g_unfactored: true,
        g_storage: SymStorage::Full,
        q_unfactored: true,
        q_storage: SymStorage::Full,
    };

    fn full(s: &SymMat) -> &Mat<f64> {
        match s {
            SymMat::Full(m) => m,
            SymMat::Packed(_) => panic!("packed"),
        }
    }

    /// Residual of 0 = Q + A'X + XA - XGX relative to |X|.
    fn residual(e: &Bb01adExample) -> f64 {
        let (a, x) = (&e.a, e.x.as_ref().unwrap());
        let r = full(&e.q) + a.transpose() * x + x * a - x * full(&e.g) * x;
        r.norm_max() / x.norm_max().max(1.0)
    }

    #[test]
    fn exact_solutions_solve_the_care() {
        for nr in [
            [1, 1],
            [1, 2],
            [2, 1],
            [2, 3],
            [2, 4],
            [2, 5],
            [2, 6],
            [3, 2],
        ] {
            let (mut dp, mut ip) = ([0.0; 7], [0; 3]);
            let e = bb01ad(Bb01adDef::Default, nr, &mut dp, &mut ip, FULL, None).unwrap();
            assert_eq!(ip, [e.n, e.m, e.p]);
            assert!(residual(&e) < 1e-8, "{nr:?}: {}", residual(&e));
        }
    }

    #[test]
    fn factored_forms_agree() {
        let fact = Bb01adForm {
            g_unfactored: false,
            g_storage: SymStorage::PackedUpper,
            q_unfactored: false,
            q_storage: SymStorage::PackedLower,
        };
        for nr in [[2, 2], [2, 6], [3, 1], [4, 1], [4, 2], [4, 3]] {
            let (mut dp, mut ip) = ([0.0; 7], [0; 3]);
            let e = bb01ad(Bb01adDef::Default, nr, &mut dp, &mut ip, FULL, None).unwrap();
            let f = bb01ad(Bb01adDef::Default, nr, &mut dp, &mut ip, fact, None).unwrap();
            let (b, c) = (f.b.unwrap(), f.c.unwrap());
            let (SymMat::Packed(rp), SymMat::Packed(wp)) = (&f.g, &f.q) else {
                panic!()
            };
            let mut r = Mat::<f64>::zeros(f.m, f.m);
            ma02dd_unpack(Uplo::Upper, rp, r.as_mut()).unwrap();
            ma02ed(Uplo::Upper, r.as_mut()).unwrap();
            let w = unpack_lower(wp, f.p);
            let rinv = r.llt(faer::Side::Lower).unwrap().inverse();
            let g = &b * &rinv * b.transpose();
            let q = c.transpose() * &w * &c;
            let gs = full(&e.g).norm_max().max(1.0);
            let qs = full(&e.q).norm_max().max(1.0);
            assert!((&g - full(&e.g)).norm_max() < 1e-10 * gs, "{nr:?}");
            assert!((&q - full(&e.q)).norm_max() < 1e-10 * qs, "{nr:?}");
        }
    }

    #[test]
    fn heat_flow_dimensions() {
        let (mut dp, mut ip) = ([0.0; 7], [10, 0, 0]);
        let e = bb01ad(Bb01adDef::NonDefault, [4, 2], &mut dp, &mut ip, FULL, None);
        // DPAR is user-supplied and zero, giving A = 0 but a valid example.
        assert!(e.is_ok());
        let (mut dp, mut ip) = ([0.0; 7], [0; 3]);
        let e = bb01ad(Bb01adDef::Default, [4, 2], &mut dp, &mut ip, FULL, None).unwrap();
        assert_eq!((e.n, e.m, e.p), (100, 1, 1));
        assert_eq!(dp[..3], [0.01, 1.0, 1.0]);
    }

    #[test]
    fn errors() {
        let (mut dp, mut ip) = ([0.0; 7], [0; 3]);
        let d = Bb01adDef::Default;
        assert_eq!(
            bb01ad(d, [5, 1], &mut dp, &mut ip, FULL, None),
            Err(Error::IllegalArgument("NR"))
        );
        assert_eq!(
            bb01ad(d, [1, 7], &mut dp, &mut ip, FULL, None),
            Err(Error::IllegalArgument("NR"))
        );
        assert!(matches!(
            bb01ad(d, [1, 3], &mut dp, &mut ip, FULL, None),
            Err(Error::Computation { info: 1, .. })
        ));
        let u = Bb01adDef::NonDefault;
        assert!(matches!(
            bb01ad(u, [2, 1], &mut dp, &mut ip, FULL, None),
            Err(Error::Computation { info: 2, .. })
        ));
        ip[0] = 0;
        assert_eq!(
            bb01ad(u, [3, 2], &mut dp, &mut ip, FULL, None),
            Err(Error::IllegalArgument("IPAR"))
        );
        ip[0] = 1;
        assert_eq!(
            bb01ad(u, [4, 4], &mut dp, &mut ip, FULL, None),
            Err(Error::IllegalArgument("IPAR"))
        );
    }

    #[test]
    fn data_file_examples() {
        let dir = std::path::Path::new("/projects/RLICOT/slicot/benchmark_data");
        if !dir.exists() {
            return;
        }
        let cases = [
            ([1, 3], 0, "BB01103.dat", (4, 2, 4)),
            ([1, 4], 0, "BB01104.dat", (8, 2, 8)),
            ([1, 5], 0, "BB01105.dat", (9, 3, 9)),
            ([1, 6], 0, "BB01106.dat", (30, 3, 5)),
            ([2, 9], 1, "BB012091.dat", (55, 2, 10)),
            ([2, 9], 2, "BB012092.dat", (55, 2, 3)),
            ([4, 4], 0, "BB01404.dat", (421, 211, 211)),
        ];
        for (nr, i0, f, dims) in cases {
            let text = std::fs::read_to_string(dir.join(f)).unwrap();
            let (mut dp, mut ip) = ([0.0; 7], [i0, 0, 0]);
            let e = bb01ad(Bb01adDef::Default, nr, &mut dp, &mut ip, FULL, Some(&text)).expect(f);
            assert_eq!((e.n, e.m, e.p), dims, "{f}");
            assert!(e.a.norm_max().is_finite() && e.a.norm_max() > 0.0, "{f}");
            let g = full(&e.g);
            assert!((g - g.transpose()).norm_max() == 0.0, "{f}");
        }
    }

    #[test]
    fn reads_list_directed_records() {
        let mut r = Records {
            lines: "1 2 3 extra\n4,\n5 2*6.0D0\n0.7+01".lines(),
        };
        assert_eq!(r.read(2), Some(vec![1.0, 2.0]));
        assert_eq!(r.read(3), Some(vec![4.0, 5.0, 6.0]));
        assert_eq!(r.read(1), Some(vec![7.0]));
        assert_eq!(r.read(1), None);
    }
}
