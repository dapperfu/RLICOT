//! BD01AD: benchmark examples for continuous-time dynamical systems, CTDSX (SSS-BD01AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::Mat;

/// Whether BD01AD uses the default parameter values (DEF = 'D') or the
/// values supplied in DPAR/IPAR (DEF = 'N').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Def {
    /// Overwrite DPAR/IPAR with the default values of the example.
    Default,
    /// Use the caller's DPAR/IPAR values.
    NonDefault,
}

/// A generated CTDSX benchmark system `E x' = A x + B u, y = C x + D u`.
#[derive(Debug, Clone)]
pub struct Bd01Example {
    /// Flags: VEC(1..3) N, M, P are set; VEC(4) E is not the identity;
    /// VEC(5..7) A, B, C are set; VEC(8) D is not the zero matrix.
    pub vec: [bool; 8],
    /// Short description of the example.
    pub note: &'static str,
    pub e: Mat<f64>,
    pub a: Mat<f64>,
    pub b: Mat<f64>,
    pub c: Mat<f64>,
    pub d: Mat<f64>,
}

/// Benchmark data files (slicot/benchmark_data), embedded at compile time.
fn data(name: &str) -> Option<&'static str> {
    Some(match name {
        "BD01103" => include_str!("../../../data/bd01/BD01103.dat"),
        "BD01104" => include_str!("../../../data/bd01/BD01104.dat"),
        "BD01105" => include_str!("../../../data/bd01/BD01105.dat"),
        "BD01106" => include_str!("../../../data/bd01/BD01106.dat"),
        "BD01107" => include_str!("../../../data/bd01/BD01107.dat"),
        "BD01108" => include_str!("../../../data/bd01/BD01108.dat"),
        "BD01109" => include_str!("../../../data/bd01/BD01109.dat"),
        "BD01110" => include_str!("../../../data/bd01/BD01110.dat"),
        "BD01203" => include_str!("../../../data/bd01/BD01203.dat"),
        "BD012051" => include_str!("../../../data/bd01/BD012051.dat"),
        "BD012052" => include_str!("../../../data/bd01/BD012052.dat"),
        "BD012053" => include_str!("../../../data/bd01/BD012053.dat"),
        "BD012054" => include_str!("../../../data/bd01/BD012054.dat"),
        "BD012055" => include_str!("../../../data/bd01/BD012055.dat"),
        "BD012056" => include_str!("../../../data/bd01/BD012056.dat"),
        "BD012057" => include_str!("../../../data/bd01/BD012057.dat"),
        "BD01206" => include_str!("../../../data/bd01/BD01206.dat"),
        "BD01304" => include_str!("../../../data/bd01/BD01304.dat"),
        _ => return None,
    })
}

/// Fortran list-directed reader: each `read` starts a new record and takes
/// values across records until it has enough; the rest of the last record
/// is skipped.
struct Reader {
    lines: std::str::Lines<'static>,
}

impl Reader {
    fn open(name: &str) -> Result<Self> {
        data(name).map(|t| Reader { lines: t.lines() }).ok_or(read_err())
    }

    fn read(&mut self, k: usize) -> Result<Vec<f64>> {
        let mut v = Vec::with_capacity(k);
        while v.len() < k {
            let line = self.lines.next().ok_or(read_err())?;
            for tok in line.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty()) {
                if v.len() == k {
                    break;
                }
                let x: f64 = tok.replace(['D', 'd'], "e").parse().map_err(|_| read_err())?;
                v.push(x);
            }
        }
        Ok(v)
    }

    /// Read `rows` records of `cols` values each into `x` row by row.
    fn rows(&mut self, x: &mut Mat<f64>, rows: usize, cols: usize) -> Result<()> {
        for i in 0..rows {
            for (j, v) in self.read(cols)?.into_iter().enumerate() {
                x[(i, j)] = v;
            }
        }
        Ok(())
    }
}

fn read_err() -> Error {
    Error::Computation { info: 1, reason: "benchmark data file could not be read" }
}

fn eye(r: usize, c: usize, diag: f64) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| if i == j { diag } else { 0.0 })
}

/// BD01AD: generate CTDSX benchmark example `nr = [group, example]`.
///
/// With `Def::Default` the example parameters are written to `dpar`/`ipar`
/// first; otherwise their values are used as given. Errors: `NR` (INFO = -2),
/// `DPAR` (-3), `IPAR` (-4) out of range; INFO = 1 if embedded data cannot be read.
///
/// Purpose: Provide the CTDSX benchmark systems without file I/O at run time.
/// Rationale: The SLICOT data files are embedded so examples cannot fail on a missing file.
/// Reference: Req: SSS-BD01AD, plans/20261218_173616_complete-slicot-port.md
pub fn bd01ad(def: Def, nr: [i32; 2], dpar: &mut [f64; 7], ipar: &mut [i32; 1]) -> Result<Bd01Example> {
    let dflt = def == Def::Default;
    let mut vec = [true, true, true, false, true, true, true, false];
    let bad_nr = Error::IllegalArgument("NR");
    let bad_dpar = Error::IllegalArgument("DPAR");
    let bad_ipar = Error::IllegalArgument("IPAR");
    let pi = std::f64::consts::PI;

    // Builder for the common "E = I, D = 0, rest zero" start.
    let zeros = |n: usize, m: usize, p: usize| {
        (eye(n, n, 1.0), Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, m), Mat::<f64>::zeros(p, n), Mat::<f64>::zeros(p, m))
    };

    let (note, e, a, b, c, d);
    match nr[0] {
        1 => {
            let (nt, n, m, p): (&'static str, usize, usize, usize) = match nr[1] {
                1 => ("Laub 1979, Ex.1", 2, 1, 2),
                2 => ("Laub 1979, Ex.2: uncontrollable-unobservable data", 2, 1, 1),
                3 => ("Beale/Shafai 1989: model of L-1011 aircraft", 4, 2, 4),
                4 => ("Bhattacharyya et al. 1983: binary distillation column", 8, 2, 8),
                5 => ("Patnaik et al. 1980: tubular ammonia reactor", 9, 3, 9),
                6 => ("Davison/Gesing 1978: J-100 jet engine", 30, 3, 5),
                7 => ("Davison 1967: binary distillation column", 11, 3, 3),
                8 => ("Chien/Ergin/Ling/Lee 1958: drum boiler", 9, 3, 2),
                9 => ("Ly, Gangsaas 1981: B-767 airplane", 55, 2, 2),
                10 => ("control surface servo for an underwater vehicle", 8, 2, 1),
                _ => return Err(bad_nr),
            };
            let (e0, mut a0, mut b0, mut c0, d0) = zeros(n, m, p);
            match nr[1] {
                1 => {
                    a0[(0, 1)] = 1.0;
                    b0[(1, 0)] = 1.0;
                    c0 = eye(p, n, 1.0);
                }
                2 => {
                    a0[(0, 0)] = 4.0;
                    a0[(1, 0)] = -4.5;
                    a0[(0, 1)] = 3.0;
                    a0[(1, 1)] = -3.5;
                    b0[(0, 0)] = 1.0;
                    b0[(1, 0)] = -1.0;
                    c0[(0, 0)] = 3.0;
                    c0[(0, 1)] = 2.0;
                }
                3 | 4 | 5 => c0 = eye(p, n, 1.0),
                7 => {
                    c0[(1, 0)] = 1.0;
                    c0[(0, 9)] = 1.0;
                    c0[(2, 10)] = 1.0;
                }
                8 => {
                    c0[(0, 5)] = 1.0;
                    c0[(1, 8)] = 1.0;
                }
                10 => c0[(0, 6)] = 1.0,
                _ => {}
            }
            if nr[1] >= 3 {
                let mut r = Reader::open(&format!("BD011{:02}", nr[1]))?;
                r.rows(&mut a0, n, n)?;
                r.rows(&mut b0, n, m)?;
                if nr[1] == 6 || nr[1] == 9 {
                    r.rows(&mut c0, p, n)?;
                }
            }
            (note, e, a, b, c, d) = (nt, e0, a0, b0, c0, d0);
        }
        2 => match nr[1] {
            1 => {
                note = "Chow/Kokotovic 1976: magnetic tape control system";
                if dflt {
                    dpar[0] = 1e-6;
                }
                if dpar[0] == 0.0 {
                    return Err(bad_dpar);
                }
                let (e0, mut a0, mut b0, mut c0, d0) = zeros(4, 1, 2);
                let eps = dpar[0];
                a0[(0, 1)] = 0.400;
                a0[(1, 2)] = 0.345;
                a0[(2, 1)] = -0.524 / eps;
                a0[(2, 2)] = -0.465 / eps;
                a0[(2, 3)] = 0.262 / eps;
                a0[(3, 3)] = -1.0 / eps;
                b0[(3, 0)] = 1.0 / eps;
                c0[(0, 0)] = 1.0;
                c0[(1, 2)] = 1.0;
                (e, a, b, c, d) = (e0, a0, b0, c0, d0);
            }
            2 => {
                note = "Arnold/Laub 1984";
                if dflt {
                    dpar[0] = 1e-6;
                }
                let eps = dpar[0];
                let mut a0 = eye(4, 4, eps);
                a0[(0, 0)] = -eps;
                a0[(1, 0)] = -1.0;
                a0[(0, 1)] = 1.0;
                a0[(1, 1)] = -eps;
                a0[(3, 2)] = -1.0;
                a0[(2, 3)] = 1.0;
                (e, a, b, c, d) = (eye(4, 4, 1.0), a0, Mat::from_fn(4, 1, |_, _| 1.0), Mat::from_fn(1, 4, |_, _| 1.0), Mat::zeros(1, 1));
            }
            3 => {
                note = "Vertical acceleration of a rigid guided missile";
                if dflt {
                    ipar[0] = 1;
                }
                if !(1..=10).contains(&ipar[0]) {
                    return Err(bad_ipar);
                }
                let (e0, mut a0, mut b0, mut c0, d0) = zeros(3, 1, 1);
                a0[(1, 0)] = 1.0;
                a0[(2, 2)] = -190.0;
                b0[(2, 0)] = 190.0;
                let mut r = Reader::open("BD01203")?;
                for _ in 0..ipar[0] {
                    for (j, v) in r.read(3)?.into_iter().enumerate() {
                        a0[(0, j)] = v;
                    }
                    for (j, v) in r.read(2)?.into_iter().enumerate() {
                        a0[(1, j + 1)] = v;
                    }
                    for (j, v) in r.read(3)?.into_iter().enumerate() {
                        c0[(0, j)] = v;
                    }
                }
                (e, a, b, c, d) = (e0, a0, b0, c0, d0);
            }
            4 => {
                note = "Senning 1980: hydraulic positioning system";
                if dflt {
                    dpar.copy_from_slice(&[1.4e4, 0.1287, 0.15, 0.01, 0.002, 0.24, 10.75]);
                }
                let out = |x: f64, lo: f64, hi: f64| x <= lo || x >= hi;
                if out(dpar[0], 9e3, 1.6e4)
                    || out(dpar[1], 0.05, 0.3)
                    || out(dpar[2], 0.05, 5.0)
                    || out(dpar[3], 0.0, 0.05)
                    || out(dpar[4], 0.103e-3, 0.35e-2)
                    || out(dpar[5], 0.001, 15.0)
                    || out(dpar[6], 10.5, 11.1)
                {
                    return Err(bad_dpar);
                }
                let (e0, mut a0, mut b0, c0, d0) = zeros(3, 1, 1);
                a0[(0, 1)] = 1.0;
                a0[(1, 1)] = -(dpar[2] + 4.0 * dpar[3] / pi) / dpar[1];
                a0[(1, 2)] = dpar[6] / dpar[1];
                a0[(2, 1)] = -4.0 * dpar[6] * dpar[0] / 874.0;
                a0[(2, 2)] = -4.0 * dpar[0] * (dpar[5] + dpar[4]) / 874.0;
                b0[(2, 0)] = -4.0 * dpar[0] / 874.0;
                (e, a, b, c, d) = (e0, a0, b0, eye(1, 3, 1.0), d0);
                let _ = c0;
            }
            5 => {
                note = "Kwakernaak/Westdyk 1985: cascade of inverted pendula";
                if dflt {
                    ipar[0] = 1;
                }
                if !(1..=7).contains(&ipar[0]) {
                    return Err(bad_ipar);
                }
                let m = if ipar[0] <= 6 { ipar[0] as usize } else { 10 };
                let (n, p) = (2 * m, m);
                let (e0, mut a0, mut b0, mut c0, d0) = zeros(n, m, p);
                let mut r = Reader::open(&format!("BD01205{}", ipar[0]))?;
                r.rows(&mut a0, n, n)?;
                r.rows(&mut b0, n, m)?;
                r.rows(&mut c0, p, n)?;
                (e, a, b, c, d) = (e0, a0, b0, c0, d0);
            }
            6 => {
                note = "Kallstrom/Astrom 1981: regulation of a ship heading";
                if dflt {
                    ipar[0] = 1;
                }
                if !(1..=5).contains(&ipar[0]) {
                    return Err(bad_ipar);
                }
                let (e0, mut a0, mut b0, mut c0, d0) = zeros(3, 1, 1);
                a0[(2, 1)] = 1.0;
                c0[(0, 2)] = 1.0;
                let mut r = Reader::open("BD01206")?;
                for _ in 0..ipar[0] {
                    for i in 0..2 {
                        for (j, v) in r.read(2)?.into_iter().enumerate() {
                            a0[(i, j)] = v;
                        }
                    }
                    for (j, v) in r.read(2)?.into_iter().enumerate() {
                        b0[(j, 0)] = v;
                    }
                }
                (e, a, b, c, d) = (e0, a0, b0, c0, d0);
            }
            7 => {
                note = "Ackermann 1989: track-guided bus";
                if dflt {
                    dpar[0] = 15.0;
                    dpar[1] = 10.0;
                }
                // The Fortran checks DPAR(1) twice; the second range is kept as written.
                if dpar[0] < 9.95 || dpar[0] > 16.0 || dpar[0] < 1.0 || dpar[0] > 20.0 {
                    return Err(bad_dpar);
                }
                let (e0, mut a0, mut b0, mut c0, d0) = zeros(5, 1, 1);
                let (m1, v) = (dpar[0], dpar[1]);
                a0[(0, 0)] = -668.0 / (m1 * v);
                a0[(0, 1)] = -1.0 + 180.4 / (m1 * v * v);
                a0[(1, 0)] = 180.4 / (10.86 * m1);
                a0[(1, 1)] = -4417.5452 / (10.86 * m1 * v);
                a0[(0, 4)] = 198.0 / (m1 * v);
                a0[(1, 4)] = 726.66 / (10.86 * m1);
                a0[(2, 0)] = v;
                a0[(2, 3)] = v;
                a0[(3, 1)] = 1.0;
                b0[(4, 0)] = 1.0;
                c0[(0, 2)] = 1.0;
                c0[(0, 3)] = 6.12;
                (e, a, b, c, d) = (e0, a0, b0, c0, d0);
            }
            _ => return Err(bad_nr),
        },
        3 => match nr[1] {
            1 => {
                note = "Laub 1979, Ex.4: string of high speed vehicles";
                if dflt {
                    ipar[0] = 20;
                }
                if ipar[0] < 2 {
                    return Err(bad_ipar);
                }
                let k = ipar[0] as usize;
                let (n, m, p) = (2 * k - 1, k, k - 1);
                let (e0, mut a0, mut b0, mut c0, d0) = zeros(n, m, p);
                for i in 1..=n {
                    if i % 2 == 1 {
                        a0[(i - 1, i - 1)] = -1.0;
                        b0[(i - 1, (i + 1) / 2 - 1)] = 1.0;
                    } else {
                        a0[(i - 1, i - 2)] = 1.0;
                        a0[(i - 1, i)] = -1.0;
                        c0[(i / 2 - 1, i - 1)] = 1.0;
                    }
                }
                (e, a, b, c, d) = (e0, a0, b0, c0, d0);
            }
            2 => {
                note = "Hodel et al. 1996: heat flow in a thin rod";
                if dflt {
                    ipar[0] = 100;
                }
                if ipar[0] < 1 {
                    return Err(bad_ipar);
                }
                let n = ipar[0] as usize;
                let t = (n + 1) as f64;
                let (e0, _, mut b0, _, d0) = zeros(n, 1, n);
                let mut a0 = eye(n, n, -2.0 * t);
                a0[(0, 0)] = -t;
                for i in 0..n - 1 {
                    a0[(i, i + 1)] = t;
                    a0[(i + 1, i)] = t;
                }
                b0[(n - 1, 0)] = t;
                (e, a, b, c, d) = (e0, a0, b0, eye(n, n, 1.0), d0);
            }
            3 => {
                note = "Laub 1979, Ex.6";
                if dflt {
                    ipar[0] = 21;
                }
                if ipar[0] < 1 {
                    return Err(bad_ipar);
                }
                let n = ipar[0] as usize;
                let (e0, mut a0, mut b0, mut c0, d0) = zeros(n, 1, 1);
                for i in 0..n - 1 {
                    a0[(i, i + 1)] = 1.0;
                }
                b0[(n - 1, 0)] = 1.0;
                c0[(0, 0)] = 1.0;
                (e, a, b, c, d) = (e0, a0, b0, c0, d0);
            }
            4 => {
                note = "Lang/Penzl 1994: rotating axle";
                if dflt {
                    ipar[0] = 211;
                }
                if !(1..=211).contains(&ipar[0]) {
                    return Err(bad_ipar);
                }
                let m = ipar[0] as usize;
                let (n, p) = (2 * m - 1, m);
                let mut r = Reader::open("BD01304")?;
                let mut dw = Vec::with_capacity(4 * m);
                for _ in 0..4 * m {
                    dw.push(r.read(1)?[0]);
                }
                // 1-based DWORK access, as in the Fortran.
                let w = |k: usize| dw[k - 1];
                let (mut e0, mut a0, mut b0, mut c0, d0) = zeros(n, m, p);
                e0[(0, 0)] = w(1);
                for i in 2..=m {
                    e0[(i - 1, i - 2)] = w((i - 2) * 4 + 1);
                    e0[(i - 1, i - 1)] = -w((i - 1) * 4 + 1);
                }
                e0[(m - 1, m - 1)] = -e0[(m - 1, m - 1)];
                for i in (1..m).rev() {
                    for j in i..=m {
                        e0[(j - 1, i - 1)] = if i == 1 {
                            e0[(j - 1, i - 1)] - e0[(j - 1, i)]
                        } else {
                            e0[(j - 1, i)] - e0[(j - 1, i - 1)]
                        };
                    }
                }
                for i in 2..=m {
                    a0[(i - 2, i - 1)] = w((i - 2) * 4 + 3);
                    a0[(i - 1, i - 1)] = -2.0 * w((i - 2) * 4 + 3) - w((i - 1) * 4 + 2);
                    a0[(i - 1, 0)] = w((i - 1) * 4 + 2) - w((i - 2) * 4 + 2);
                    a0[(i - 2, m + i - 2)] = w((i - 1) * 4);
                    a0[(i - 1, m + i - 2)] = -2.0 * w((i - 1) * 4);
                    if i < m {
                        a0[(i, i - 1)] = w((i - 2) * 4 + 3);
                        for j in i + 1..=m {
                            a0[(j - 1, i - 1)] += w((j - 2) * 4 + 2) - w((j - 1) * 4 + 2);
                        }
                        a0[(i, m + i - 2)] = w((i - 1) * 4);
                    }
                }
                a0[(0, 0)] = -w(2);
                // For m = 1 the Fortran writes A(1,2) and A(1,M+1) outside the
                // 1-by-1 result; those stores do not belong to A and are skipped.
                if m >= 2 {
                    a0[(0, 1)] = -w(3);
                    a0[(0, m)] = -a0[(0, m)];
                }
                for k in 0..m - 1 {
                    a0[(m + k, 1 + k)] = 1.0;
                }
                for i in 2..=m {
                    b0[(i - 1, i - 1)] = -1.0;
                    b0[(i - 1, i - 2)] = 1.0;
                    c0[(i - 1, i - 1)] = w((i - 2) * 4 + 3);
                    c0[(i - 1, m + i - 2)] = w((i - 1) * 4);
                }
                b0[(0, 0)] = 1.0;
                c0[(0, 0)] = 1.0;
                (e, a, b, c, d) = (e0, a0, b0, c0, d0);
            }
            _ => return Err(bad_nr),
        },
        4 => match nr[1] {
            1 => {
                note = "Rosen/Wang 1995: control of 1-dim. heat flow";
                if dflt {
                    ipar[0] = 100;
                    dpar.copy_from_slice(&[0.01, 1.0, 1.0, 0.2, 0.3, 0.2, 0.3]);
                }
                if ipar[0] < 2 {
                    return Err(bad_ipar);
                }
                vec[3] = true;
                let n = ipar[0] as usize;
                let app = (n + 1) as f64;
                let ttemp = -dpar[0] * app;
                let temp = 1.0 / (6.0 * app);
                let mut e0 = eye(n, n, 4.0 * temp);
                let mut a0 = eye(n, n, 2.0 * ttemp);
                for i in 0..n - 1 {
                    a0[(i + 1, i)] = -ttemp;
                    a0[(i, i + 1)] = -ttemp;
                    e0[(i + 1, i)] = temp;
                    e0[(i, i + 1)] = temp;
                }
                // Integral of the hat function i over [lo, hi] (Fortran loop 420).
                let hat = |i: usize, lo: f64, hi: f64| {
                    let fi = i as f64;
                    let x1 = lo.max((fi - 1.0) / app);
                    let x2 = hi.min((fi + 1.0) / app);
                    if x1 >= x2 {
                        return 0.0;
                    }
                    let mut v = x2 - x1;
                    let t = x2.min(fi / app);
                    if x1 < t {
                        v += app * (t * t - x1 * x1) / 2.0;
                        v += fi * (x1 - t);
                    }
                    let t = x1.max(fi / app);
                    if t < x2 {
                        v -= app * (x2 * x2 - t * t) / 2.0;
                        v -= fi * (t - x2);
                    }
                    v
                };
                let b0 = Mat::from_fn(n, 1, |i, _| hat(i + 1, dpar[3], dpar[4]) * dpar[1]);
                let c0 = Mat::from_fn(1, n, |_, i| hat(i + 1, dpar[5], dpar[6]) * dpar[2]);
                (e, a, b, c, d) = (e0, a0, b0, c0, Mat::zeros(1, 1));
            }
            2 => {
                note = "Hench et al. 1995: coupled springs, dashpots, masses";
                if dflt {
                    ipar[0] = 30;
                    dpar[0] = 4.0;
                    dpar[1] = 4.0;
                    dpar[2] = 1.0;
                }
                if ipar[0] < 2 {
                    return Err(bad_ipar);
                }
                vec[3] = true;
                let l = ipar[0] as usize;
                let n = 2 * l;
                let mut e0 = eye(n, n, dpar[0]);
                let mut a0 = Mat::<f64>::zeros(n, n);
                let temp = -2.0 * dpar[2];
                for i in 1..=l {
                    e0[(i - 1, i - 1)] = 1.0;
                    a0[(i - 1, i + l - 1)] = 1.0;
                    a0[(i + l - 1, i + l - 1)] = -dpar[1];
                    if i < l {
                        a0[(i + l - 1, i)] = dpar[2];
                        a0[(i + l, i - 1)] = dpar[2];
                        if i > 1 {
                            a0[(i + l - 1, i - 1)] = temp;
                        }
                    }
                }
                a0[(l, 0)] = -dpar[2];
                a0[(n - 1, l - 1)] = -dpar[2];
                let mut b0 = Mat::<f64>::zeros(n, 2);
                b0[(l, 0)] = 1.0;
                b0[(n - 1, 1)] = -1.0;
                (e, a, b, c, d) = (e0, a0, b0, eye(n, n, 1.0), Mat::zeros(n, 2));
            }
            _ => return Err(bad_nr),
        },
        _ => return Err(bad_nr),
    }
    Ok(Bd01Example { vec, note, e, a, b, c, d })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(nr: [i32; 2]) -> Bd01Example {
        bd01ad(Def::Default, nr, &mut [0.0; 7], &mut [0]).unwrap()
    }

    #[test]
    fn all_default_examples_build() {
        let dims = [
            ([1, 1], 2, 1, 2), ([1, 2], 2, 1, 1), ([1, 3], 4, 2, 4), ([1, 4], 8, 2, 8),
            ([1, 5], 9, 3, 9), ([1, 6], 30, 3, 5), ([1, 7], 11, 3, 3), ([1, 8], 9, 3, 2),
            ([1, 9], 55, 2, 2), ([1, 10], 8, 2, 1), ([2, 1], 4, 1, 2), ([2, 2], 4, 1, 1),
            ([2, 3], 3, 1, 1), ([2, 4], 3, 1, 1), ([2, 5], 2, 1, 1), ([2, 6], 3, 1, 1),
            ([2, 7], 5, 1, 1), ([3, 1], 39, 20, 19), ([3, 2], 100, 1, 100), ([3, 3], 21, 1, 1),
            ([3, 4], 421, 211, 211), ([4, 1], 100, 1, 1), ([4, 2], 60, 2, 60),
        ];
        for (nr, n, m, p) in dims {
            let x = run(nr);
            assert_eq!((x.a.nrows(), x.b.ncols(), x.c.nrows()), (n, m, p), "{nr:?}");
            assert_eq!((x.e.nrows(), x.d.nrows(), x.d.ncols()), (n, p, m));
            assert!(x.a.as_ref().norm_max().is_finite());
        }
    }

    #[test]
    fn file_examples_take_selected_record() {
        // BD01203 record 1: A(1,:) = -0.327 -63.94 -155.96.
        let x = run([2, 3]);
        assert_eq!(x.a[(0, 1)], -63.94);
        assert_eq!(x.a[(1, 2)], -0.237);
        // BD01206 record 1: A(1,:) = -0.895 -0.286.
        let x = run([2, 6]);
        assert_eq!((x.a[(0, 0)], x.a[(0, 1)]), (-0.895, -0.286));
        assert_eq!(x.a[(2, 1)], 1.0);
        // BD012051 (one pendulum): A = [0 1; 9.8 0].
        let x = run([2, 5]);
        assert_eq!(x.a[(1, 0)], 9.8);
        assert_eq!(x.c[(0, 0)], 1.0);
    }

    #[test]
    fn defaults_and_flags() {
        let mut dpar = [0.0; 7];
        let mut ipar = [0];
        let x = bd01ad(Def::Default, [4, 1], &mut dpar, &mut ipar).unwrap();
        assert!(x.vec[3] && !x.vec[7]);
        assert_eq!((ipar[0], dpar[0]), (100, 0.01));
        // Hat functions sum to one inside (0, 1), so B sums to the length 0.1.
        let s: f64 = (0..100).map(|i| x.b[(i, 0)]).sum();
        assert!((s - 0.1).abs() < 1e-12, "{s}");
        let x = run([3, 2]);
        assert_eq!((x.a[(0, 0)], x.a[(1, 1)], x.a[(0, 1)]), (-101.0, -202.0, 101.0));
    }

    #[test]
    fn illegal_arguments() {
        let mut d = [0.0; 7];
        let mut i = [0];
        assert_eq!(bd01ad(Def::Default, [5, 1], &mut d, &mut i).unwrap_err(), Error::IllegalArgument("NR"));
        assert_eq!(bd01ad(Def::Default, [1, 11], &mut d, &mut i).unwrap_err(), Error::IllegalArgument("NR"));
        assert_eq!(bd01ad(Def::NonDefault, [2, 1], &mut d, &mut i).unwrap_err(), Error::IllegalArgument("DPAR"));
        assert_eq!(bd01ad(Def::NonDefault, [3, 1], &mut d, &mut [1]).unwrap_err(), Error::IllegalArgument("IPAR"));
        assert_eq!(bd01ad(Def::NonDefault, [2, 5], &mut d, &mut [8]).unwrap_err(), Error::IllegalArgument("IPAR"));
    }

    #[test]
    fn rotating_axle_smallest() {
        let x = bd01ad(Def::NonDefault, [3, 4], &mut [0.0; 7], &mut [1]).unwrap();
        assert_eq!((x.a.nrows(), x.b.ncols()), (1, 1));
        assert_eq!(x.b[(0, 0)], 1.0);
    }
}
