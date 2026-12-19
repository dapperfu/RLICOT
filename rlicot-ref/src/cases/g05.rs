//! Comparison cases for group g05: dg01md dg01nd dg01ny dg01od fb01qd fb01rd fb01sd fb01td fb01vd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::d::dg01::{self, FourierDir, Scramble, Weights};

/// Purpose: Register the DG01 and FB01 comparison cases.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "dg01md", illegal: &[dg01_bad_n as fn() -> Problem], make: dg01md_make, rust: dg01md_rust, fortran: dg01md_fortran, ..Case::DEFAULT },
    Case { name: "dg01nd", illegal: &[dg01nd_bad_n as fn() -> Problem], make: dg01nd_make, rust: dg01nd_rust, fortran: dg01nd_fortran, ..Case::DEFAULT },
    Case { name: "dg01ny", make: dg01ny_make, rust: dg01ny_rust, fortran: dg01ny_fortran, ..Case::DEFAULT },
    Case { name: "dg01od", illegal: &[dg01od_bad_n as fn() -> Problem], make: dg01od_make, rust: dg01od_rust, fortran: dg01od_fortran, ..Case::DEFAULT },
];

// ---- DG01 shared ----

const INDI: [(FourierDir, u8); 2] = [(FourierDir::Direct, b'D'), (FourierDir::Inverse, b'I')];

/// Signal length for size n: the next power of two, at least 2.
fn pow2(n: usize) -> usize {
    n.max(2).next_power_of_two()
}

fn signal(rng: &mut SmallRng, len: usize) -> Problem {
    Problem { mats: vec![random_mat(rng, len, 1), random_mat(rng, len, 1)], ints: vec![rng.random_range(0..2)], ..Default::default() }
}

/// Complex FFT driver shared by DG01MD / DG01ND / DG01NY. mats = [XR, XI]; ints = [indi].
fn dg01_rust(p: &mut Problem, f: fn(FourierDir, &mut [f64], &mut [f64]) -> rlicot::error::Result<()>) -> Status {
    let indi = pick(&INDI, p.ints[0]).0;
    let [xr, xi] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&f(indi, xr.col_as_slice_mut(0), xi.col_as_slice_mut(0)))
}

// ---- DG01MD: complex FFT. N = len, power of 2 >= 2 ----

fn dg01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    signal(rng, pow2(n))
}

fn dg01md_rust(p: &mut Problem) -> Status {
    dg01_rust(p, dg01::dg01md)
}

fn dg01md_fortran(p: &mut Problem) -> Status {
    let indi = pick(&INDI, p.ints[0]).1;
    let [xr, xi] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(xr.nrows()), 0);
    unsafe { ffi::dg01md_(&indi, &mut n, xr.as_ptr_mut(), xi.as_ptr_mut(), &mut info, 1) };
    Status::from_info(info)
}

/// N = 6 is not a power of 2: Rust "N", Fortran INFO = -2.
fn dg01_bad_n() -> Problem {
    Problem { mats: vec![ones(6, 1), ones(6, 1)], ints: vec![0], ..Default::default() }
}

// ---- DG01ND: real FFT. len = N + 1, N a power of 2 >= 2 ----

fn dg01nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    signal(rng, pow2(n) + 1)
}

fn dg01nd_rust(p: &mut Problem) -> Status {
    dg01_rust(p, dg01::dg01nd)
}

fn dg01nd_fortran(p: &mut Problem) -> Status {
    let indi = pick(&INDI, p.ints[0]).1;
    let [xr, xi] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(xr.nrows() - 1), 0);
    unsafe { ffi::dg01nd_(&indi, &mut n, xr.as_ptr_mut(), xi.as_ptr_mut(), &mut info, 1) };
    Status::from_info(info)
}

/// N = 6 (length 7) is not a power of 2: Rust "N", Fortran INFO = -2.
fn dg01nd_bad_n() -> Problem {
    Problem { mats: vec![ones(7, 1), ones(7, 1)], ints: vec![0], ..Default::default() }
}

// ---- DG01NY: real-FFT split step. len = N + 1, any N >= 1 (no argument checks in Fortran) ----

fn dg01ny_make(n: usize, rng: &mut SmallRng) -> Problem {
    signal(rng, n.max(1) + 1)
}

fn dg01ny_rust(p: &mut Problem) -> Status {
    dg01_rust(p, dg01::dg01ny)
}

fn dg01ny_fortran(p: &mut Problem) -> Status {
    let indi = pick(&INDI, p.ints[0]).1;
    let [xr, xi] = &mut p.mats[..] else { unreachable!() };
    let mut n = dim(xr.nrows() - 1);
    unsafe { ffi::dg01ny_(&indi, &mut n, xr.as_ptr_mut(), xi.as_ptr_mut(), 1) };
    Status::Ok
}

// ---- DG01OD: Hartley transform. mats = [A1, A2, W]; ints = [scr, wght on exit] ----
// One call with WGHT = 'N' on A1 computes W, a second call with WGHT = 'A' reuses it on A2.

const SCR: [(Scramble, u8); 3] = [(Scramble::None, b'N'), (Scramble::Input, b'I'), (Scramble::Output, b'O')];

fn dg01od_make(n: usize, rng: &mut SmallRng) -> Problem {
    // n = 0 and 1 are legal quick returns here, so keep them.
    let len = if n <= 1 { n } else { n.next_power_of_two() };
    let wlen = len.max(1);
    Problem {
        mats: vec![random_mat(rng, len, 1), random_mat(rng, len, 1), Mat::zeros(wlen, 1)],
        ints: vec![rng.random_range(0..3), 0],
        ..Default::default()
    }
}

fn dg01od_rust(p: &mut Problem) -> Status {
    let scr = pick(&SCR, p.ints[0]).0;
    let [a1, a2, w] = &mut p.mats[..] else { unreachable!() };
    let mut wght = Weights::NotAvailable;
    let r = dg01::dg01od(scr, &mut wght, a1.col_as_slice_mut(0), w.col_as_slice_mut(0));
    if r.is_err() {
        return Status::from_result(&r);
    }
    p.ints[1] = (wght == Weights::Available) as i32;
    let mut again = Weights::Available;
    Status::from_result(&dg01::dg01od(scr, &mut again, a2.col_as_slice_mut(0), w.col_as_slice_mut(0)))
}

fn dg01od_fortran(p: &mut Problem) -> Status {
    let scr = pick(&SCR, p.ints[0]).1;
    let [a1, a2, w] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(a1.nrows()), 0);
    let mut wght = b'N';
    unsafe { ffi::dg01od_(&scr, &mut wght, &mut n, a1.as_ptr_mut(), w.as_ptr_mut(), &mut info, 1, 1) };
    if info != 0 {
        return Status::from_info(info);
    }
    p.ints[1] = (wght == b'A') as i32;
    let again = b'A';
    unsafe { ffi::dg01od_(&scr, &again, &mut n, a2.as_ptr_mut(), w.as_ptr_mut(), &mut info, 1, 1) };
    Status::from_info(info)
}

/// N = 6 is not a power of 2: Rust "N", Fortran INFO = -3.
fn dg01od_bad_n() -> Problem {
    Problem { mats: vec![ones(6, 1), ones(6, 1), ones(6, 1)], ints: vec![0, 0], ..Default::default() }
}
