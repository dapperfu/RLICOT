//! Comparison cases for group g04: bb01ad bb02ad bb03ad bb04ad bd01ad bd02ad de01od de01pd df01md dk01md fd01ad.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::d::{de01, df01, dg01, dk01};
use rlicot::f::fd01;

/// Purpose: Cases of group g04 (benchmark generators, signal processing, fast RLS filter).
/// Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "de01od", illegal: &[de01_bad_n as fn() -> Problem], make: de01_make, rust: de01od_rust, fortran: de01od_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "de01pd", illegal: &[de01_bad_n as fn() -> Problem], make: de01_make, rust: de01pd_rust, fortran: de01pd_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "df01md", illegal: &[df01md_bad_n as fn() -> Problem], make: df01md_make, rust: df01md_rust, fortran: df01md_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "dk01md", illegal: &[dk01md_bad_n as fn() -> Problem], make: dk01md_make, rust: dk01md_rust, fortran: dk01md_fortran, ..Case::DEFAULT },
    Case { name: "bb01ad", sizes: SCALAR_SIZES, illegal: &[bb01ad_bad_nr as fn() -> Problem], make: bb01ad_make, rust: bb01ad_rust, fortran: bb01ad_fortran, known_mismatch: Some("PARDEF(2,3) and PARDEF(2,6) are .1D7 = 1e6 in the Fortran but 1e7 in src/b/bb01/bb01ad.rs PARDEF, so default examples 2.3 and 2.6 differ (A(1,2) = 1e7 vs 1e6)"), ..Case::DEFAULT },
    Case { name: "bb02ad", sizes: SCALAR_SIZES, illegal: &[bb02ad_bad_nr as fn() -> Problem], make: bb02ad_make, rust: bb02ad_rust, fortran: bb02ad_fortran, ..Case::DEFAULT },
    Case { name: "bb03ad", sizes: LYAP_SIZES, illegal: &[lyap_bad_nr as fn() -> Problem], make: bb03ad_make, rust: bb03ad_rust, fortran: bb03ad_fortran, clean: lyap_clean, ..Case::DEFAULT },
    Case { name: "bb04ad", sizes: LYAP_SIZES, illegal: &[lyap_bad_nr as fn() -> Problem], make: bb04ad_make, rust: bb04ad_rust, fortran: bb04ad_fortran, clean: lyap_clean, ..Case::DEFAULT },
    Case { name: "bd01ad", sizes: SCALAR_SIZES, illegal: &[bd_bad_nr as fn() -> Problem], make: bd01ad_make, rust: bd01ad_rust, fortran: bd01ad_fortran, ..Case::DEFAULT },
    Case { name: "bd02ad", sizes: SCALAR_SIZES, illegal: &[bd_bad_nr as fn() -> Problem], make: bd02ad_make, rust: bd02ad_rust, fortran: bd02ad_fortran, ..Case::DEFAULT },
    Case { name: "fd01ad", illegal: &[fd01ad_bad_lambda as fn() -> Problem], make: fd01ad_make, rust: fd01ad_rust, fortran: fd01ad_fortran, ..Case::DEFAULT },
];

fn col(v: Vec<f64>) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// A single-column faer matrix as a contiguous slice.
fn slice(a: &mut Mat<f64>) -> &mut [f64] {
    let n = a.nrows();
    if n == 0 {
        return &mut [];
    }
    // SAFETY: column 0 of a faer Mat is contiguous with n entries.
    unsafe { std::slice::from_raw_parts_mut(a.as_ptr_mut(), n) }
}

// ---- DE01OD / DE01PD: convolution. mats = [a, b, w]; ints = [conv] ----

const CONV: [(de01::Conv, u8); 2] = [(de01::Conv::Convolution, b'C'), (de01::Conv::Deconvolution, b'D')];

fn de01_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.next_power_of_two().max(2);
    // Deconvolution divides by the transform of b: a dominant b[0] keeps it away from zero.
    let mut b = random_mat(rng, n, 1);
    b[(0, 0)] = n as f64 + 1.0;
    Problem { mats: vec![random_mat(rng, n, 1), b, Mat::zeros(n, 1)], ints: vec![rng.random_range(0..2)], ..Default::default() }
}

fn de01_bad_n() -> Problem {
    Problem { mats: vec![Mat::zeros(3, 1), Mat::zeros(3, 1), Mat::zeros(3, 1)], ints: vec![0], ..Default::default() }
}

fn de01od_rust(p: &mut Problem) -> Status {
    let conv = pick(&CONV, p.ints[0]).0;
    let [a, b, _] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&de01::de01od(conv, slice(a), slice(b)))
}

fn de01od_fortran(p: &mut Problem) -> Status {
    let conv = pick(&CONV, p.ints[0]).1;
    let [a, b, _] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(a.nrows()), 0);
    unsafe { ffi::de01od_(&conv, &mut n, a.as_ptr_mut(), b.as_ptr_mut(), &mut info, 1) };
    Status::from_info(info)
}

fn de01pd_rust(p: &mut Problem) -> Status {
    let conv = pick(&CONV, p.ints[0]).0;
    let [a, b, w] = &mut p.mats[..] else { unreachable!() };
    let mut wght = dg01::Weights::NotAvailable;
    Status::from_result(&de01::de01pd(conv, &mut wght, slice(a), slice(b), slice(w)))
}

fn de01pd_fortran(p: &mut Problem) -> Status {
    let conv = pick(&CONV, p.ints[0]).1;
    let [a, b, w] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(a.nrows()), 0);
    // DG01OD overwrites WGHT with 'A', so it must be writable memory, not a constant.
    let mut wght = b'N';
    unsafe { ffi::de01pd_(&conv, &mut wght,&mut n, a.as_ptr_mut(), b.as_ptr_mut(), w.as_ptr_mut(), &mut info, 1, 1) };
    Status::from_info(info)
}

// ---- DF01MD: sine/cosine transform. mats = [a]; scalars = [dt]; ints = [sico] ----

const SICO: [(df01::SinCos, u8); 2] = [(df01::SinCos::Sine, b'S'), (df01::SinCos::Cosine, b'C')];

fn df01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.next_power_of_two().max(4) + 1;
    Problem { mats: vec![random_mat(rng, n, 1)], scalars: vec![rng.random_range(0.01..2.0)], ints: vec![rng.random_range(0..2)] }
}

fn df01md_bad_n() -> Problem {
    Problem { mats: vec![Mat::zeros(6, 1)], scalars: vec![1.0], ints: vec![0] }
}

fn df01md_rust(p: &mut Problem) -> Status {
    let sico = pick(&SICO, p.ints[0]).0;
    Status::from_result(&df01::df01md(sico, p.scalars[0], slice(&mut p.mats[0])))
}

fn df01md_fortran(p: &mut Problem) -> Status {
    let sico = pick(&SICO, p.ints[0]).1;
    let a = &mut p.mats[0];
    let (mut n, mut dt, mut info) = (dim(a.nrows()), p.scalars[0], 0);
    let mut dwork = vec![0.0; a.nrows() + 1];
    unsafe { ffi::df01md_(&sico, &mut n, &mut dt, a.as_ptr_mut(), dwork.as_mut_ptr(), &mut info, 1) };
    Status::from_info(info)
}

// ---- DK01MD: windowing. mats = [a]; ints = [type] ----

const WINDOW: [(dk01::Window, u8); 3] = [(dk01::Window::Hamming, b'M'), (dk01::Window::Hann, b'N'), (dk01::Window::Quadratic, b'Q')];

fn dk01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![random_mat(rng, n.max(2), 1)], ints: vec![rng.random_range(0..3)], ..Default::default() }
}

fn dk01md_bad_n() -> Problem {
    Problem { mats: vec![Mat::zeros(0, 1)], ints: vec![0], ..Default::default() }
}

fn dk01md_rust(p: &mut Problem) -> Status {
    let typ = pick(&WINDOW, p.ints[0]).0;
    Status::from_result(&dk01::dk01md(typ, slice(&mut p.mats[0])))
}

fn dk01md_fortran(p: &mut Problem) -> Status {
    let typ = pick(&WINDOW, p.ints[0]).1;
    let a = &mut p.mats[0];
    let (mut n, mut info) = (dim(a.nrows()), 0);
    let mut one = 0.0;
    let ptr = if a.nrows() == 0 { &mut one as *mut f64 } else { a.as_ptr_mut() };
    unsafe { ffi::dk01md_(&typ, &mut n, ptr, &mut info, 1) };
    Status::from_info(info)
}

// ---- FD01AD: fast RLS update.
// mats = [xf, epsbck, cteta, steta, yq, salph]; scalars = [lambda, xin, yin, efor, epos, eout]; ints = [jp, iwarn] ----

const JP: [(fd01::Jp, u8); 2] = [(fd01::Jp::Both, b'B'), (fd01::Jp::Prediction, b'P')];

fn fd01ad_make(l: usize, rng: &mut SmallRng) -> Problem {
    // A consistent filter state: |epsbck(1:L)| = 0.5 keeps sqrt(1 - norm^2) real,
    // and (cteta, steta) are genuine rotations.
    let mut eb = random_mat(rng, l + 1, 1);
    let nrm = (0..l).map(|i| eb[(i, 0)] * eb[(i, 0)]).sum::<f64>().sqrt();
    for i in 0..l {
        eb[(i, 0)] *= 0.5 / nrm;
    }
    eb[(l, 0)] = 0.75f64.sqrt();
    let th: Vec<f64> = (0..l).map(|_| rng.random_range(-3.0..3.0)).collect();
    let ct = col(th.iter().map(|t| t.cos()).collect());
    let st = col(th.iter().map(|t| t.sin()).collect());
    Problem {
        mats: vec![random_mat(rng, l, 1), eb, ct, st, random_mat(rng, l, 1), Mat::zeros(l, 1)],
        scalars: vec![rng.random_range(0.9..1.0), rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0), rng.random_range(0.5..2.0), 0.0, 0.0],
        ints: vec![rng.random_range(0..2), 0],
    }
}

fn fd01ad_bad_lambda() -> Problem {
    let mut p = fd01ad_make(4, &mut crate::rng(1));
    p.scalars[0] = 1.5;
    p
}

fn fd01ad_rust(p: &mut Problem) -> Status {
    let jp = pick(&JP, p.ints[0]).0;
    let [lambda, xin, yin, mut efor, ..] = p.scalars[..] else { unreachable!() };
    let [xf, eb, ct, st, yq, sa] = &mut p.mats[..] else { unreachable!() };
    let r = fd01::fd01ad(jp, lambda, xin, yin, &mut efor, slice(xf), slice(eb), slice(ct), slice(st), slice(yq), slice(sa));
    if let Ok(o) = &r {
        p.scalars[3..].copy_from_slice(&[efor, o.epos, o.eout.unwrap_or(0.0)]);
        p.ints[1] = o.iwarn;
    }
    Status::from_result(&r)
}

fn fd01ad_fortran(p: &mut Problem) -> Status {
    let jp = pick(&JP, p.ints[0]).1;
    let [mut lambda, mut xin, mut yin, mut efor, mut epos, mut eout] = p.scalars[..] else { unreachable!() };
    let [xf, eb, ct, st, yq, sa] = &mut p.mats[..] else { unreachable!() };
    let (mut l, mut iwarn, mut info) = (dim(xf.nrows()), 0, 0);
    unsafe {
        ffi::fd01ad_(
            &jp, &mut l, &mut lambda, &mut xin, &mut yin, &mut efor, xf.as_ptr_mut(), eb.as_ptr_mut(), ct.as_ptr_mut(),
            st.as_ptr_mut(), yq.as_ptr_mut(), &mut epos, &mut eout, sa.as_ptr_mut(), &mut iwarn, &mut info, 1,
        )
    };
    if info == 0 {
        p.scalars[3..].copy_from_slice(&[efor, epos, eout]);
        p.ints[1] = iwarn;
    }
    Status::from_info(info)
}

// ---- Benchmark generators (BB01AD..BB04AD, BD01AD, BD02AD) ----
//
// Inputs live in `ints`/`scalars`; each adapter appends its outputs (matrices
// cut to their documented leading part, availability flags, dimensions) so
// the comparison sees only defined data. The fixed-collection generators use
// the default parameters (DEF = 'D') and draw the example number from the
// seed, so their benchmark size is SCALAR_SIZES.

use rlicot::b::{bb01, bb02, bb03, bb04, bd01, bd02};

/// Purpose: Locate the SLICOT benchmark data files the Fortran generators open by relative name.
/// Rationale: The Fortran reads `BB01103.dat` etc. from the working directory; the checkout keeps them in `slicot/benchmark_data`.
/// Assumptions: The worktree lies inside the repository that holds `slicot/` (found by walking up from the crate).
/// Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn bench_dir() -> Option<std::path::PathBuf> {
    let mut d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf();
    loop {
        let c = d.join("slicot/benchmark_data");
        if c.is_dir() {
            return Some(c);
        }
        if !d.pop() {
            return None;
        }
    }
}

/// Purpose: Run a Fortran generator with the benchmark data directory as working directory.
/// Constraints: The comparison runs cases sequentially, so the process-wide cwd change is restored before returning.
fn in_bench_dir<R>(f: impl FnOnce() -> R) -> R {
    let old = std::env::current_dir().expect("cwd");
    if let Some(d) = bench_dir() {
        std::env::set_current_dir(d).expect("chdir");
    }
    let r = f();
    std::env::set_current_dir(old).expect("chdir back");
    r
}

fn bench_file(name: &str) -> Option<String> {
    std::fs::read_to_string(bench_dir()?.join(name)).ok()
}

/// Fortran output buffers: larger than any default example.
const NB: usize = 400;

fn lead(a: &Mat<f64>, r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| a[(i, j)])
}

/// First `len` entries of the column-major buffer behind `a` (Fortran packed storage).
fn packed(a: &Mat<f64>, len: usize) -> Mat<f64> {
    // SAFETY: a faer Mat owns col_stride * ncols contiguous entries.
    let s = unsafe { std::slice::from_raw_parts(a.as_ptr(), a.col_stride() as usize * a.ncols()) };
    col(s[..len].to_vec())
}

fn empty() -> Mat<f64> {
    Mat::zeros(0, 0)
}

fn sym_out(full: bool, buf: &Mat<f64>, d: usize) -> Mat<f64> {
    if full { lead(buf, d, d) } else { packed(buf, d * (d + 1) / 2) }
}

fn nr_pick(list: &[(i32, i32)], rng: &mut SmallRng) -> (i32, i32) {
    list[rng.random_range(0..list.len())]
}

/// Outputs are undefined on error: drop them on both sides.
fn status_and_clear(p: &mut Problem, s: Status) -> Status {
    if s != Status::Ok {
        p.mats.clear();
    }
    s
}

// ---- BB01AD: CAREX. ints = [nr1, nr2, gu, gs, qu, qs, ipar(3)] + outputs; scalars = dpar(7) ----

/// Examples needing a data file are drawn only when the file directory is found.
fn bb01_list() -> Vec<(i32, i32)> {
    let have = bench_dir().is_some();
    let mut v = vec![];
    for (g, k) in [(1, 6), (2, 9), (3, 2), (4, 4)] {
        for e in 1..=k {
            let data = (g == 1 && e >= 3) || (g == 2 && e == 9) || (g == 4 && e == 4);
            if have || !data {
                v.push((g, e));
            }
        }
    }
    v
}

const STORE: [bb01::SymStorage; 3] = [bb01::SymStorage::Full, bb01::SymStorage::PackedUpper, bb01::SymStorage::PackedLower];

fn bb01ad_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (g, e) = nr_pick(&bb01_list(), rng);
    Problem {
        scalars: vec![0.0; 7],
        ints: vec![g, e, rng.random_range(0..2), rng.random_range(0..3), rng.random_range(0..2), rng.random_range(0..3), 1, 0, 0],
        ..Default::default()
    }
}

fn bb01ad_bad_nr() -> Problem {
    let mut p = bb01ad_make(1, &mut crate::rng(1));
    p.ints[..2].copy_from_slice(&[1, 7]);
    p
}

fn bb01ad_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let form = bb01::Bb01adForm { g_unfactored: i[2] == 1, g_storage: STORE[i[3] as usize], q_unfactored: i[4] == 1, q_storage: STORE[i[5] as usize] };
    let mut dpar: [f64; 7] = p.scalars[..].try_into().unwrap();
    let mut ipar = [i[6] as usize, i[7] as usize, i[8] as usize];
    let file = match (i[0], i[1]) {
        (1, e) if e >= 3 => Some(format!("BB0110{e}.dat")),
        (2, 9) => Some(if ipar[0] == 2 { "BB012092.dat" } else { "BB012091.dat" }.to_string()),
        (4, 4) => Some("BB01404.dat".to_string()),
        _ => None,
    };
    let data = file.and_then(|f| bench_file(&f));
    let r = bb01::bb01ad(bb01::Bb01adDef::Default, [i[0] as usize, i[1] as usize], &mut dpar, &mut ipar, form, data.as_deref());
    if let Ok(x) = &r {
        let sym = |s: &bb01::SymMat| match s {
            bb01::SymMat::Full(m) => m.clone(),
            bb01::SymMat::Packed(v) => col(v.clone()),
        };
        p.mats = vec![x.a.clone(), x.b.clone().unwrap_or_else(empty), x.c.clone().unwrap_or_else(empty), sym(&x.g), sym(&x.q), x.x.clone().unwrap_or_else(empty)];
        p.scalars.copy_from_slice(&dpar);
        p.ints.extend([x.n as i32, x.m as i32, x.p as i32, x.b.is_some() as i32, x.c.is_some() as i32, x.x.is_some() as i32]);
    }
    let s = Status::from_result(&r);
    status_and_clear(p, s)
}

fn bb01ad_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let sto = |k: i32| match k {
        0 => (1, 0),
        1 => (0, 1),
        _ => (0, 0),
    };
    let (gf, gu) = sto(i[3]);
    let (qf, qu) = sto(i[5]);
    let mut bpar = [i[2], gf, gu, i[4], qf, qu];
    let mut nr = [i[0], i[1]];
    let mut ipar = [i[6], i[7], i[8]];
    let mut dpar = p.scalars.clone();
    let mut chpar = [b' '; 255];
    let mut vec = [0i32; 9];
    let (mut n, mut m, mut pp, mut info) = (0, 0, 0, 0);
    let [mut a, mut b, mut c, mut g, mut q, mut x] = std::array::from_fn(|_| Mat::<f64>::zeros(NB, NB));
    let (mut la, mut lb, mut lc, mut lg, mut lq, mut lx) = (ld(&a), ld(&b), ld(&c), ld(&g), ld(&q), ld(&x));
    let mut dwork = vec![0.0; NB * NB];
    let mut ldwork = dim(NB * NB);
    in_bench_dir(|| unsafe {
        ffi::bb01ad_(
            &b'D', nr.as_mut_ptr(), dpar.as_mut_ptr(), ipar.as_mut_ptr(), bpar.as_mut_ptr(), chpar.as_mut_ptr(), vec.as_mut_ptr(),
            &mut n, &mut m, &mut pp, a.as_ptr_mut(), &mut la, b.as_ptr_mut(), &mut lb, c.as_ptr_mut(), &mut lc, g.as_ptr_mut(), &mut lg,
            q.as_ptr_mut(), &mut lq, x.as_ptr_mut(), &mut lx, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 255,
        )
    });
    if info == 0 {
        let (n, m, pu) = (n as usize, m as usize, pp as usize);
        let gd = if i[2] == 1 { n } else { m };
        let qd = if i[4] == 1 { n } else { pu };
        p.mats = vec![
            lead(&a, n, n),
            if vec[4] != 0 { lead(&b, n, m) } else { empty() },
            if vec[5] != 0 { lead(&c, pu, n) } else { empty() },
            sym_out(gf == 1, &g, gd),
            sym_out(qf == 1, &q, qd),
            if vec[8] != 0 { lead(&x, n, n) } else { empty() },
        ];
        p.scalars.copy_from_slice(&dpar);
        p.ints.extend([n as i32, m as i32, pu as i32, (vec[4] != 0) as i32, (vec[5] != 0) as i32, (vec[8] != 0) as i32]);
    }
    status_and_clear(p, Status::from_info(info))
}

// ---- BB02AD: DAREX. ints = [nr1, nr2, bpar(7), ipar(3)] + outputs; scalars = dpar(4) ----

fn bb02_list() -> Vec<(i32, i32)> {
    let have = bench_dir().is_some();
    let mut v = vec![];
    for (g, k) in [(1, 13), (2, 5), (4, 1)] {
        for e in 1..=k {
            let data = g == 1 && ((5..=8).contains(&e) || [10, 11, 13].contains(&e));
            if have || !data {
                v.push((g, e));
            }
        }
    }
    v
}

fn bb02ad_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (g, e) = nr_pick(&bb02_list(), rng);
    let mut ints = vec![g, e];
    ints.extend((0..7).map(|_| rng.random_range(0..2)));
    ints.extend([0, 0, 0]);
    Problem { scalars: vec![0.0; 4], ints, ..Default::default() }
}

fn bb02ad_bad_nr() -> Problem {
    let mut p = bb02ad_make(1, &mut crate::rng(1));
    p.ints[..2].copy_from_slice(&[1, 14]);
    p
}

fn bb02ad_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let bpar: [bool; 7] = std::array::from_fn(|k| i[2 + k] == 1);
    let mut dpar: [f64; 4] = p.scalars[..].try_into().unwrap();
    let mut ipar = [i[9] as usize, i[10] as usize, i[11] as usize];
    let dir = bench_dir().unwrap_or_else(|| ".".into());
    let r = bb02::bb02ad(bb02::Bb02Def::Default, (i[0] as usize, i[1] as usize), &mut dpar, &mut ipar, &bpar, &dir);
    if let Ok(x) = &r {
        let sym = |s: &bb02::SymStore| match s {
            bb02::SymStore::Full(m) => m.clone(),
            bb02::SymStore::PackedUpper(v) | bb02::SymStore::PackedLower(v) => col(v.clone()),
        };
        let v = x.vec;
        p.mats = vec![
            x.a.clone(),
            if v[4] { lead(&x.b, x.n, x.m) } else { empty() },
            if v[5] { lead(&x.c, x.p, x.n) } else { empty() },
            sym(&x.q),
            sym(&x.r),
            x.s.clone().unwrap_or_else(empty),
            x.x.clone().unwrap_or_else(empty),
        ];
        p.scalars.copy_from_slice(&dpar);
        p.ints.extend([x.n as i32, x.m as i32, x.p as i32]);
        p.ints.extend(v.iter().map(|&b| b as i32));
    }
    let s = Status::from_result(&r);
    status_and_clear(p, s)
}

fn bb02ad_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let mut bpar: [i32; 7] = std::array::from_fn(|k| i[2 + k]);
    let mut nr = [i[0], i[1]];
    let mut ipar = [i[9], i[10], i[11]];
    let mut dpar = p.scalars.clone();
    let mut chpar = [b' '; 255];
    let mut vec = [0i32; 10];
    let (mut n, mut m, mut pp, mut info) = (0, 0, 0, 0);
    let [mut a, mut b, mut c, mut q, mut r, mut s, mut x] = std::array::from_fn(|_| Mat::<f64>::zeros(NB, NB));
    let (mut la, mut lb, mut lc, mut lq, mut lr, mut ls, mut lx) = (ld(&a), ld(&b), ld(&c), ld(&q), ld(&r), ld(&s), ld(&x));
    let mut dwork = vec![0.0; NB * NB];
    let mut ldwork = dim(NB * NB);
    in_bench_dir(|| unsafe {
        ffi::bb02ad_(
            &b'D', nr.as_mut_ptr(), dpar.as_mut_ptr(), ipar.as_mut_ptr(), bpar.as_mut_ptr(), chpar.as_mut_ptr(), vec.as_mut_ptr(),
            &mut n, &mut m, &mut pp, a.as_ptr_mut(), &mut la, b.as_ptr_mut(), &mut lb, c.as_ptr_mut(), &mut lc, q.as_ptr_mut(), &mut lq,
            r.as_ptr_mut(), &mut lr, s.as_ptr_mut(), &mut ls, x.as_ptr_mut(), &mut lx, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 255,
        )
    });
    if info == 0 {
        let (n, m, pu) = (n as usize, m as usize, pp as usize);
        let qd = if bpar[0] == 1 { n } else { pu };
        let rd = if bpar[3] == 1 { n } else { m };
        p.mats = vec![
            lead(&a, n, n),
            if vec[4] != 0 { lead(&b, n, m) } else { empty() },
            if vec[5] != 0 { lead(&c, pu, n) } else { empty() },
            sym_out(bpar[1] == 1, &q, qd),
            sym_out(bpar[4] == 1, &r, rd),
            if vec[8] != 0 { lead(&s, n, m) } else { empty() },
            if vec[9] != 0 { lead(&x, n, n) } else { empty() },
        ];
        p.scalars.copy_from_slice(&dpar);
        p.ints.extend([n as i32, m as i32, pu as i32]);
        p.ints.extend(vec.iter().map(|&b| (b != 0) as i32));
    }
    status_and_clear(p, Status::from_info(info))
}

// ---- BB03AD / BB04AD: CTLEX / DTLEX, scalable by IPAR(1), user parameters (DEF = 'N').
// ints = [nr2, ipar] + [ipar_out, vec(8), n, m]; scalars = dpar(2); mats (out) = [e, a, y, b, x, u] ----

const LYAP_SIZES: &[usize] = &[4, 16, 64, 128];

fn lyap_make(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let ex = rng.random_range(1..=4);
    let d0 = match ex {
        1 => rng.random_range(1.01..1.2),
        2 if discrete => rng.random_range(-0.9..0.9),
        2 => rng.random_range(-1.0..-0.1),
        3 => rng.random_range(0.0..12.0),
        _ => rng.random_range(1.0..1.2),
    };
    let ipar = if ex == 4 { (n / 3).max(1) } else { n.max(2) };
    Problem { scalars: vec![d0, rng.random_range(1.01..1.2)], ints: vec![ex, dim(ipar)], ..Default::default() }
}

fn bb03ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    lyap_make(n, rng, false)
}

fn bb04ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    lyap_make(n, rng, true)
}

fn lyap_bad_nr() -> Problem {
    Problem { scalars: vec![1.5, 1.5], ints: vec![5, 4], ..Default::default() }
}

type LyapRust = fn(bb03::BenchDef, [i32; 2], &mut [f64; 2], &mut [i32; 1]) -> rlicot::error::Result<bb03::LyapBenchmark>;

fn lyap_rust(p: &mut Problem, f: LyapRust) -> Status {
    let mut dpar: [f64; 2] = p.scalars[..].try_into().unwrap();
    let mut ipar = [p.ints[1]];
    let r = f(bb03::BenchDef::NonDefault, [4, p.ints[0]], &mut dpar, &mut ipar);
    if let Ok(x) = &r {
        p.mats = vec![x.e.clone(), x.a.clone(), x.y.clone(), lead(&x.b, x.m, x.n), x.x.clone(), x.u.clone()];
        p.ints.push(ipar[0]);
        p.ints.extend(x.vec.iter().map(|&b| b as i32));
        p.ints.extend([x.n as i32, x.m as i32]);
    }
    let s = Status::from_result(&r);
    status_and_clear(p, s)
}

type LyapFfi = unsafe extern "C" fn(
    *const u8, *mut i32, *mut f64, *mut i32, *mut i32, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32,
    *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *const u8, *mut f64, *mut i32, *mut i32, usize, usize,
);

fn lyap_fortran(p: &mut Problem, f: LyapFfi) -> Status {
    let mut nr = [4, p.ints[0]];
    let mut ipar = [p.ints[1]];
    let mut dpar = p.scalars.clone();
    let nmax = 3 * (p.ints[1].max(1) as usize) + 2;
    let mut vec = [0i32; 8];
    let (mut n, mut m, mut info) = (0, 0, 0);
    let [mut e, mut a, mut y, mut x, mut u] = std::array::from_fn(|_| Mat::<f64>::zeros(nmax, nmax));
    let mut b = Mat::<f64>::zeros(1, nmax);
    let (mut le, mut la, mut ly, mut lb, mut lx, mut lu) = (ld(&e), ld(&a), ld(&y), ld(&b), ld(&x), ld(&u));
    let mut note = [b' '; 70];
    let mut dwork = vec![0.0; 2 * nmax];
    let mut ldwork = dim(2 * nmax);
    unsafe {
        f(
            &b'N', nr.as_mut_ptr(), dpar.as_mut_ptr(), ipar.as_mut_ptr(), vec.as_mut_ptr(), &mut n, &mut m, e.as_ptr_mut(), &mut le,
            a.as_ptr_mut(), &mut la, y.as_ptr_mut(), &mut ly, b.as_ptr_mut(), &mut lb, x.as_ptr_mut(), &mut lx, u.as_ptr_mut(), &mut lu,
            note.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 70,
        )
    };
    if info == 0 {
        let (nu, mu) = (n as usize, m as usize);
        p.mats = vec![lead(&e, nu, nu), lead(&a, nu, nu), lead(&y, nu, nu), lead(&b, mu, nu), lead(&x, nu, nu), lead(&u, nu, nu)];
        p.ints.push(ipar[0]);
        p.ints.extend(vec.iter().map(|&b| (b != 0) as i32));
        p.ints.extend([n, m]);
    }
    status_and_clear(p, Status::from_info(info))
}

/// X and U are defined only when VEC(7) / VEC(8) say so (ints[3 + k] is VEC(k + 1)).
fn lyap_clean(p: &mut Problem) {
    if p.mats.len() == 6 {
        for (k, flag) in [(4, 3 + 6), (5, 3 + 7)] {
            if p.ints[flag] == 0 {
                p.mats[k].fill(0.0);
            }
        }
    }
}

fn bb03ad_rust(p: &mut Problem) -> Status {
    lyap_rust(p, bb03::bb03ad)
}

fn bb03ad_fortran(p: &mut Problem) -> Status {
    lyap_fortran(p, ffi::bb03ad_)
}

fn bb04ad_rust(p: &mut Problem) -> Status {
    lyap_rust(p, bb04::bb04ad)
}

fn bb04ad_fortran(p: &mut Problem) -> Status {
    lyap_fortran(p, ffi::bb04ad_)
}

// ---- BD01AD / BD02AD: CTDSX / DTDSX descriptor systems, default parameters.
// ints = [nr1, nr2, ipar] + [ipar_out, vec(8), n, m, p]; scalars = dpar(7); mats (out) = [e, a, b, c, d] ----

fn bd_list(groups: &[(i32, i32)]) -> Vec<(i32, i32)> {
    groups.iter().flat_map(|&(g, k)| (1..=k).map(move |e| (g, e))).collect()
}

fn bd01ad_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (g, e) = nr_pick(&bd_list(&[(1, 10), (2, 7), (3, 4), (4, 2)]), rng);
    Problem { scalars: vec![0.0; 7], ints: vec![g, e, 0], ..Default::default() }
}

fn bd02ad_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (g, e) = nr_pick(&bd_list(&[(1, 12), (2, 1), (3, 1)]), rng);
    Problem { scalars: vec![0.0; 7], ints: vec![g, e, 0], ..Default::default() }
}

fn bd_bad_nr() -> Problem {
    Problem { scalars: vec![0.0; 7], ints: vec![1, 99, 0], ..Default::default() }
}

fn bd_push(p: &mut Problem, ipar: i32, vec: [bool; 8], mats: [&Mat<f64>; 5]) {
    let (n, m, pp) = (mats[1].nrows(), mats[2].ncols(), mats[3].nrows());
    p.mats = mats.iter().map(|x| (*x).clone()).collect();
    p.ints.push(ipar);
    p.ints.extend(vec.iter().map(|&b| b as i32));
    p.ints.extend([n as i32, m as i32, pp as i32]);
}

fn bd01ad_rust(p: &mut Problem) -> Status {
    let mut dpar: [f64; 7] = p.scalars[..].try_into().unwrap();
    let mut ipar = [p.ints[2]];
    let r = bd01::bd01ad(bd01::Def::Default, [p.ints[0], p.ints[1]], &mut dpar, &mut ipar);
    if let Ok(x) = &r {
        p.scalars.copy_from_slice(&dpar);
        bd_push(p, ipar[0], x.vec, [&x.e, &x.a, &x.b, &x.c, &x.d]);
    }
    let s = Status::from_result(&r);
    status_and_clear(p, s)
}

fn bd02ad_rust(p: &mut Problem) -> Status {
    let mut dpar = p.scalars.clone();
    let mut ipar = [p.ints[2]];
    let r = bd02::bd02ad(bd02::Bd02Def::Default, [p.ints[0], p.ints[1]], &mut dpar, &mut ipar);
    if let Ok(x) = &r {
        p.scalars.copy_from_slice(&dpar);
        bd_push(p, ipar[0], x.vec, [&x.e, &x.a, &x.b, &x.c, &x.d]);
    }
    let s = Status::from_result(&r);
    status_and_clear(p, s)
}

type BdFfi = unsafe extern "C" fn(
    *const u8, *mut i32, *mut f64, *mut i32, *mut i32, *mut i32, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64,
    *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *const u8, *mut f64, *mut i32, *mut i32, usize, usize,
);

fn bd_fortran(p: &mut Problem, f: BdFfi) -> Status {
    let mut nr = [p.ints[0], p.ints[1]];
    let mut ipar = [p.ints[2]];
    let mut dpar = p.scalars.clone();
    let mut vec = [0i32; 8];
    let (mut n, mut m, mut pp, mut info) = (0, 0, 0, 0);
    let [mut e, mut a, mut b, mut c, mut d] = std::array::from_fn(|_| Mat::<f64>::zeros(NB, NB));
    let (mut le, mut la, mut lb, mut lc, mut lde) = (ld(&e), ld(&a), ld(&b), ld(&c), ld(&d));
    let mut note = [b' '; 70];
    let mut dwork = vec![0.0; 4 * NB];
    let mut ldwork = dim(4 * NB);
    in_bench_dir(|| unsafe {
        f(
            &b'D', nr.as_mut_ptr(), dpar.as_mut_ptr(), ipar.as_mut_ptr(), vec.as_mut_ptr(), &mut n, &mut m, &mut pp, e.as_ptr_mut(), &mut le,
            a.as_ptr_mut(), &mut la, b.as_ptr_mut(), &mut lb, c.as_ptr_mut(), &mut lc, d.as_ptr_mut(), &mut lde, note.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 70,
        )
    });
    if info == 0 {
        let (nu, mu, pu) = (n as usize, m as usize, pp as usize);
        p.scalars.copy_from_slice(&dpar);
        let v: [bool; 8] = std::array::from_fn(|k| vec[k] != 0);
        bd_push(p, ipar[0], v, [&lead(&e, nu, nu), &lead(&a, nu, nu), &lead(&b, nu, mu), &lead(&c, pu, nu), &lead(&d, pu, mu)]);
    }
    status_and_clear(p, Status::from_info(info))
}

fn bd01ad_fortran(p: &mut Problem) -> Status {
    bd_fortran(p, ffi::bd01ad_)
}

fn bd02ad_fortran(p: &mut Problem) -> Status {
    bd_fortran(p, ffi::bd02ad_)
}
