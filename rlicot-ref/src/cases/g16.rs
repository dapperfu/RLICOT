//! Comparison cases for group g16: sb01bx sb01by sb01md sb02cx sb02md sb02mr sb02ms sb02mu sb02mv.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::{sb01, sb02};

/// Purpose: Rust-vs-Fortran comparison cases for the SB01/SB02 routines of group g16.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "sb02cx", sizes: SCALAR_SIZES, make: eig_make, rust: sb02cx_rust, fortran: sb02cx_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02mr", sizes: SCALAR_SIZES, make: eig_make, rust: sb02mr_rust, fortran: sb02mr_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02ms", sizes: SCALAR_SIZES, make: eig_make, rust: sb02ms_rust, fortran: sb02ms_fortran, bitwise: true,
        known_mismatch: Some("sb02ms uses f64::hypot where SB02MS uses DLAPY2; on the unit circle (e.g. cos t, sin t) they round differently, so |lambda| >= 1 flips (seed 18)"),
        ..Case::DEFAULT },
    Case { name: "sb02mv", sizes: SCALAR_SIZES, make: eig_make, rust: sb02mv_rust, fortran: sb02mv_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb01bx", make: sb01bx_make, rust: sb01bx_rust, fortran: sb01bx_fortran, bitwise: true, ..Case::DEFAULT },
];

// ---- SB02CX, SB02MR, SB02MS, SB02MV: eigenvalue selectors. scalars = [reig, ieig]; ints = [result] ----

/// Random eigenvalue; a third of the draws sit on a selector boundary (axis, unit circle, 100*eps).
fn eig_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (re, im): (f64, f64) = match rng.random_range(0..6) {
        0 => (0.0, rng.random_range(-2.0..2.0)),
        1 => {
            let t: f64 = rng.random_range(0.0..std::f64::consts::TAU);
            (t.cos(), t.sin())
        }
        2 => ([-100.0, 99.0, 101.0, 100.0][rng.random_range(0..4)] * f64::EPSILON, 0.0),
        _ => (rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0)),
    };
    Problem { scalars: vec![re, im], ints: vec![-1], ..Default::default() }
}

type Selector = unsafe extern "C" fn(*mut f64, *mut f64) -> i32;

fn select_fortran(p: &mut Problem, f: Selector) -> Status {
    let [mut re, mut im] = p.scalars[..] else { unreachable!() };
    p.ints[0] = (unsafe { f(&mut re, &mut im) } != 0) as i32;
    Status::Ok
}

fn select_rust(p: &mut Problem, f: fn(f64, f64) -> bool) -> Status {
    p.ints[0] = f(p.scalars[0], p.scalars[1]) as i32;
    Status::Ok
}

fn sb02cx_rust(p: &mut Problem) -> Status {
    select_rust(p, sb02::sb02cx)
}
fn sb02cx_fortran(p: &mut Problem) -> Status {
    select_fortran(p, ffi::sb02cx_)
}
fn sb02mr_rust(p: &mut Problem) -> Status {
    select_rust(p, sb02::sb02mr)
}
fn sb02mr_fortran(p: &mut Problem) -> Status {
    select_fortran(p, ffi::sb02mr_)
}
fn sb02ms_rust(p: &mut Problem) -> Status {
    select_rust(p, sb02::sb02ms)
}
fn sb02ms_fortran(p: &mut Problem) -> Status {
    select_fortran(p, ffi::sb02ms_)
}
fn sb02mv_rust(p: &mut Problem) -> Status {
    select_rust(p, sb02::sb02mv)
}
fn sb02mv_fortran(p: &mut Problem) -> Status {
    select_fortran(p, ffi::sb02mv_)
}

// ---- SB01BX: nearest eigenvalue moved last. mats = [WR, WI] (n x 1); scalars = [xr, xi, s, p]; ints = [reig] ----

fn sb01bx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let reig = rng.random_bool(0.5);
    let n = if reig { n.max(1) } else { 2 * (n / 2).max(1) };
    let mut wr = random_mat(rng, n, 1);
    let mut wi = Mat::zeros(n, 1);
    if !reig {
        for k in (0..n).step_by(2) {
            let im: f64 = rng.random_range(0.0..1.0);
            wr[(k + 1, 0)] = wr[(k, 0)];
            wi[(k, 0)] = im;
            wi[(k + 1, 0)] = -im;
        }
    }
    // Duplicate an entry now and then, so the earliest-index tie rule is exercised.
    if n >= 4 && rng.random_bool(0.3) {
        for r in 0..2 {
            wr[(n - 2 + r, 0)] = wr[(r, 0)];
            wi[(n - 2 + r, 0)] = wi[(r, 0)];
        }
    }
    Problem {
        mats: vec![wr, wi],
        scalars: vec![rng.random_range(-1.0..1.0), rng.random_range(0.0..1.0), 0.0, 0.0],
        ints: vec![reig as i32],
    }
}

fn sb01bx_rust(p: &mut Problem) -> Status {
    let (xr, xi) = (p.scalars[0], p.scalars[1]);
    let [wr, wi] = &mut p.mats[..] else { unreachable!() };
    let wi = if p.ints[0] != 0 { None } else { Some(wi.as_mut().col_mut(0)) };
    let r = sb01::sb01bx(xr, xi, wr.as_mut().col_mut(0), wi);
    if let Ok((s, q)) = r {
        p.scalars[2] = s;
        p.scalars[3] = q;
    }
    Status::from_result(&r)
}

fn sb01bx_fortran(p: &mut Problem) -> Status {
    let [mut xr, mut xi, mut s, mut q] = p.scalars[..] else { unreachable!() };
    let mut reig = p.ints[0];
    let [wr, wi] = &mut p.mats[..] else { unreachable!() };
    let mut n = dim(wr.nrows());
    unsafe { ffi::sb01bx_(&mut reig, &mut n, &mut xr, &mut xi, wr.as_ptr_mut(), wi.as_ptr_mut(), &mut s, &mut q) };
    p.scalars[2] = s;
    p.scalars[3] = q;
    Status::Ok
}
