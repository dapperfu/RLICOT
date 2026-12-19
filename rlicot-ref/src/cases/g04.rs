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
    unsafe { ffi::de01pd_(&conv, &b'N', &mut n, a.as_ptr_mut(), b.as_ptr_mut(), w.as_ptr_mut(), &mut info, 1, 1) };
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
